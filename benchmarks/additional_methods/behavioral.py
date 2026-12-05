# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 GameMatch contributors

"""Evaluate cumulative pre-match player profiles on released LoL professional rosters."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gamematch.models.behavioral import BehavioralRating

DIGESTS = (
    "e05b8b9a1f3f5b28b271da8937febcfa627ea116fefa9b0ea496e1100c1a8caa",
    "fa33ab1d7ccf2ac9ca0eb9006773c1a5be1bf9193ae3cc6e7a59ace70d66c753",
)
COLUMNS = [
    "player_kills",
    "player_assists",
    "total_damage_dealt_to_champions",
    "wards_placed",
    "player_deaths",
    "win",
]


def evaluate(metadata, stats):
    for path, digest in zip((metadata, stats), DIGESTS):
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"unexpected checksum for {path.name}")
    data = pd.read_csv(stats, usecols=["game_id", "player_id", "team_id", *COLUMNS])
    dates = pd.read_csv(metadata, usecols=["game_id", "date"])
    data = data.merge(dates, on="game_id", validate="many_to_one").dropna()
    # Aggregate by day first. Only a player's previous dates may enter their profile.
    data["day"] = data.date.str[:10]
    data["appearances"] = 1
    sums = data.groupby(["player_id", "day"])[[*COLUMNS, "appearances"]].sum()
    history = sums.groupby(level=0).cumsum() - sums
    profiles = history[COLUMNS].div(history.appearances.replace(0, np.nan), axis=0)
    profiles.columns = ["history_" + c for c in COLUMNS]
    profiles["history_player_deaths"] *= -1
    data = data.join(profiles, on=["player_id", "day"], validate="many_to_one")
    train = data[data.day < "2023"]
    test = data[data.day >= "2023"]
    model = BehavioralRating().fit(train[profiles.columns], train.win.astype(int))
    report = {}
    for name, method in [
        ("weighted", "weighted"),
        ("equal_weight", "sum"),
        ("previous_win_rate", COLUMNS.index("win")),
    ]:
        frame = test.assign(rating=model.scores(test[profiles.columns], method=method))
        teams = (
            frame.groupby(["game_id", "team_id"])
            .agg(
                size=("player_id", "nunique"),
                skill=("rating", "max"),
                won=("win", "first"),
                labels=("win", "nunique"),
            )
            .reset_index()
        )
        fields = teams.groupby("game_id")
        valid = (
            (fields.size() == 2)
            & (fields["size"].min() == 5)
            & (fields["size"].max() == 5)
            & (fields["labels"].max() == 1)
            & (fields["won"].sum() == 1)
        )
        rows = teams[teams.game_id.isin(valid[valid].index)]
        win = rows[rows.won].set_index("game_id").skill
        lose = rows[~rows.won].set_index("game_id").skill
        report[name] = float(((win > lose).sum() + 0.5 * (win == lose).sum()) / len(win))
    return {
        "train_player_rows": len(train),
        "test_games": len(win),
        "features": COLUMNS,
        "weights": model.weights.tolist(),
        "accuracy_half_credit_for_tie": report,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("stats", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(evaluate(args.metadata, args.stats), indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
