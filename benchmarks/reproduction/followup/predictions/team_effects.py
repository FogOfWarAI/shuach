"""Historical Shuach PIE adaptation and Elo controls on observed player and champion drafts."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

from gamematch.models.ratings import TeamElo
from gamematch.models.survey_team_effects import MonotoneTeamRating, matchup_terms


def metrics(y, p):
    return {
        "log_loss": log_loss(y, p),
        "brier": brier_score_loss(y, p),
        "auc": roc_auc_score(y, p),
        "accuracy": accuracy_score(y, np.asarray(p) >= 0.5),
    }


def draft_days(path):
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "dd5d01b8fc84ca4e9c788eab942f73bf9a580be542a2ef6041dbf03733e80a7c"
    ):
        raise ValueError("Unexpected Oracle's Elixir snapshot")
    data = pd.read_csv(
        path, usecols=["date", "gameid", "player", "champion", "side", "position", "result"]
    )
    f = data.loc[data.position.ne("team")].dropna()
    f["day"] = f.date.str[:10]
    for day, group in f.groupby("day", sort=True):
        fixtures = []
        for _, game in group.groupby("gameid", sort=True):
            sides = [game.loc[game.side.eq(name)] for name in ("Blue", "Red")]
            if (
                any(len(side) != 5 or side.result.nunique() != 1 for side in sides)
                or game.player.nunique() != 10
                or game.result.nunique() != 2
            ):
                continue
            fixtures.append(
                (
                    [s.player.tolist() for s in sides],
                    [s.champion.tolist() for s in sides],
                    int(sides[0].result.iloc[0]),
                )
            )
        if fixtures:
            yield day, fixtures


def evaluate(path):
    elo, model = TeamElo(), MonotoneTeamRating()
    interaction_model = MonotoneTeamRating()
    matchup_weights = Counter()
    interaction_scores = []
    dates, ys, elo_p, pie_p = [], [], [], []
    for day, fixtures in draft_days(path):
        changes, elo_changes = Counter(), Counter()
        nonlinear_changes, matchup_changes = Counter(), Counter()
        for rosters, champs, y in fixtures:
            p = model.probabilities(rosters)
            if not np.allclose(
                p, model.probabilities([r[::-1] for r in rosters])
            ) or not np.allclose(p[::-1], model.probabilities(rosters[::-1])):
                raise RuntimeError("Permutation property failed")
            changes.update(model.gradients(rosters, 1 - y))
            terms = matchup_terms(champs)
            offsets = [sum(matchup_weights[k] * v for k, v in t.items()) for t in terms]
            nonlinear = interaction_model.probabilities(rosters, offsets)
            nonlinear_changes.update(interaction_model.gradients(rosters, 1 - y, offsets))
            for i, t in enumerate(terms):
                for edge, v in t.items():
                    matchup_changes[edge] += 0.5 * (float(i == 1 - y) - nonlinear[i]) * v
            interaction_scores.append(nonlinear[0])
            e = float(expit(elo.features(rosters)))
            for sign, team in zip((1, -1), rosters):
                for player in team:
                    elo_changes[player] += sign * elo.k * (y - e)
            dates.append(day)
            ys.append(y)
            elo_p.append(e)
            pie_p.append(p[0])
        model.skill.update(changes)
        interaction_model.skill.update(nonlinear_changes)
        matchup_weights.update(matchup_changes)
        for k, delta in elo_changes.items():
            elo.ratings[k] += delta
    dates, y = np.array(dates), np.array(ys)
    tr = dates < "2020-07"
    te = ~tr
    first = {
        "original_status_at_first_run": "blocked",
        "adaptation": "Monotone log-mean-exp pooling and multiway softmax. Daily simultaneous outcome-gradient updates, using only earlier dates. Two teams per observed match.",
        "tests": {
            "within_team_permutation": "all fixtures",
            "team_order_equivariance": "all fixtures",
        },
        "metrics": {
            "mean_team_elo": metrics(y[te], np.array(elo_p)[te]),
            "monotone_online": metrics(y[te], np.array(pie_p)[te]),
            "monotone_with_antisymmetric_champion_matchups": metrics(
                y[te], np.array(interaction_scores)[te]
            ),
        },
    }
    return {
        "records": [40],
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "train": int(tr.sum()),
        "test": int(te.sum()),
        "cutoff": "2020-07-01",
        "PIE": first,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(evaluate(a.data), indent=2) + "\n", encoding="utf8")
