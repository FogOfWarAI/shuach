"""Score the observed winner across every squad in complete public PUBG matches."""

import argparse
import hashlib
import json
from collections import Counter
from itertools import groupby
from pathlib import Path

import duckdb
import numpy as np
from scipy.special import softmax

from gamematch.models.survey_team_effects import MonotoneTeamRating

SHA = "63d437f51455b32c2dc58f730a5e891dbc38a8b834825ff9beb2306174b77f69"


def evaluate(path):
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != SHA:
            raise ValueError("Unexpected PUBG release")
    db = duckdb.connect()
    db.execute("SET threads=2")
    rows = db.execute(
        """
        SELECT CAST(date AS DATE),match_id,team_id,MIN(game_size),MIN(team_placement),
               MAX(team_placement),list(player_name ORDER BY player_name)
        FROM read_csv(?,header=true)
        WHERE hash(match_id)%16=0 AND party_size IN (2,4)
        GROUP BY date,match_id,team_id ORDER BY date,match_id,team_id""",
        [str(path)],
    ).fetchall()
    db.close()
    games = []
    for (date, match_id), rows in groupby(rows, key=lambda r: (r[0], r[1])):
        teams = list(rows)
        rosters = [r[-1] for r in teams]
        flat = [p for roster in rosters for p in roster]
        places = [r[4] for r in teams]
        if (
            len(teams) < 3
            or any(r[3] != len(teams) or r[4] != r[5] for r in teams)
            or places.count(1) != 1
            or len(flat) != len(set(flat))
            or None in flat
        ):
            continue
        games.append((date, match_id, rosters, places.index(1)))
    cutoff = games[len(games) * 4 // 5][0]
    models = {"mean_pool": Counter(), "monotone_pool": MonotoneTeamRating()}
    results = {k: [] for k in ("uniform", *models)}
    members = []
    train_games = 0
    for day, batch in groupby(games, key=lambda g: g[0]):
        changes = {k: Counter() for k in models}
        for _, _, teams, winner in batch:
            mean_ratings = models["mean_pool"]
            p = softmax([np.mean([mean_ratings[v] for v in team]) for team in teams])
            q = models["monotone_pool"].probabilities(teams)
            changes["monotone_pool"].update(models["monotone_pool"].gradients(teams, winner))
            for j, team in enumerate(teams):
                for player in team:
                    changes["mean_pool"][player] += 0.12 * (int(j == winner) - p[j]) / len(team)
            if day < cutoff:
                train_games += 1
                continue
            members.append(len(teams))
            for k, prob in (
                ("uniform", np.full(len(teams), 1 / len(teams))),
                ("mean_pool", p),
                ("monotone_pool", q),
            ):
                top = prob == prob.max()
                label = np.arange(len(teams)) == winner
                results[k].append(
                    [
                        -np.log(prob[winner]),
                        np.square(prob - label).sum(),
                        int(top[winner]) / top.sum(),
                    ]
                )
        models["mean_pool"].update(changes["mean_pool"])
        models["monotone_pool"].skill.update(changes["monotone_pool"])
    return {
        "record": 40,
        "source_sha256": SHA,
        "cutoff": str(cutoff),
        "complete_fixtures": len(games),
        "training": train_games,
        "heldout": len(members),
        "teams_per_test_game": [min(members), max(members)],
        "mean_test_teams": float(np.mean(members)),
        "metrics": {
            k: dict(
                zip(("winner_logloss", "multiclass_brier", "fractional_top1"), np.mean(v, axis=0))
            )
            for k, v in results.items()
        },
        "protocol": "Hash-sample 1/16 of shard-zero 2/4-person-party fixtures. Require all recorded game_size teams, unique participants and one winner. Inputs are squad membership and previously observed results. Update together after each day, including during test. Tied best teams share top-1 credit. Adaptation inspired by the PIE abstract.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(
        json.dumps(evaluate(a.data), indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
