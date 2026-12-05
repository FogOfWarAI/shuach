"""Fit Myślak & Deja table 3 with observed blue and red sides in Oracle's Elixir."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import accuracy_score, log_loss

from gamematch.models.role_preference import RolePreference


def evaluate(file):
    if (
        hashlib.sha256(file.read_bytes()).hexdigest()
        != "dd5d01b8fc84ca4e9c788eab942f73bf9a580be542a2ef6041dbf03733e80a7c"
    ):
        raise ValueError("expected the dated October 16 2020 CSV")
    data = pd.read_csv(
        file, usecols=["gameid", "date", "side", "team", "position", "player", "result"]
    ).dropna()
    roles = RolePreference()
    X, y, train = [], [], []
    games = 0
    for day, rows in data.sort_values(["date", "gameid"]).groupby(
        data.date.astype(str).str[:10], sort=True
    ):
        staged = []
        for _, game in rows.groupby("gameid", sort=False):
            if game.player.nunique() != 10 or len(game) != 10:
                continue
            rosters = [game[game.side == s] for s in ("Blue", "Red")]
            if any(
                len(t) != 5 or t.position.nunique() != 5 or t.result.nunique() != 1 for t in rosters
            ):
                continue
            if game.result.nunique() != 2:
                continue
            games += 1
            lineups = [list(zip(t.player, t.position)) for t in rosters]
            counts = [roles.count(side) for side in lineups]
            staged.extend(lineups)
            if None not in counts:
                X.append(counts)
                y.append(int(rosters[0].result.iloc[0]))
                train.append(day < "2020-07-01")
        for side in staged:
            roles.observe(side)
    x, y, train = np.array(X), np.array(y), np.array(train)
    roles.fit(x[train], y[train])
    p = {
        "fitted_role_logit": roles.probabilities(x[~train]),
        "published_table3": expit(0.0721 + 0.1144 * x[~train, 0] - 0.1076 * x[~train, 1]),
        "training_blue_frequency": np.repeat(y[train].mean(), sum(~train)),
    }
    return {
        "record": 209,
        "fixture_source": "Oracle's Elixir snapshot 2020-10-16; professional mixed leagues",
        "roster_key": "published player name",
        "input_games": games,
        "training_games": int(sum(train)),
        "test_games": int(sum(~train)),
        "cutoff": "2020-07-01",
        "modes": "Previous days only; last 30 role observations, at least 10 per player. Tied favorite does not count.",
        "fitted": [float(roles.model.intercept_[0]), *roles.model.coef_[0].tolist()],
        "published": [0.0721, 0.1144, -0.1076],
        "metrics": {
            k: {
                "log_loss": float(log_loss(y[~train], v)),
                "accuracy": float(accuracy_score(y[~train], v > 0.5)),
            }
            for k, v in p.items()
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.write_text(json.dumps(evaluate(a.csv), indent=2) + "\n", encoding="utf-8")
