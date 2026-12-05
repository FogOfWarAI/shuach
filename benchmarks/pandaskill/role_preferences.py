"""Test the two preferred-position count predictors of Myślak and Deja, table 3."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from replay import DIGESTS
from sklearn.metrics import accuracy_score, log_loss

from gamematch.models.role_preference import RolePreference


def evaluate(directory):
    names = ["raw/game_metadata.csv", "raw/game_players_stats.csv"]
    for name in names:
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != DIGESTS[name]:
            raise ValueError(f"unexpected input {name}")
    dates = pd.read_csv(directory / names[0], usecols=["game_id", "date"])
    stats = pd.read_csv(
        directory / names[1], usecols=["game_id", "team_id", "player_id", "win", "role"]
    )
    rows = (
        stats.merge(dates, validate="many_to_one")
        .dropna()
        .sort_values(["date", "game_id", "team_id", "player_id"])
    )
    role = RolePreference()
    x, y, train = [], [], []
    eligible = 0
    for day, dated in rows.groupby(rows.date.str[:10], sort=False):
        staged = []
        for _, frame in dated.groupby("game_id", sort=False):
            teams = list(frame.groupby("team_id", sort=True))
            if len(teams) != 2 or frame.player_id.nunique() != 10:
                continue
            if any(len(t) != 5 or t.role.nunique() != 5 or t.win.nunique() != 1 for _, t in teams):
                continue
            if frame.win.nunique() != 2:
                continue
            eligible += 1
            rosters = [list(zip(t.player_id, t.role, strict=True)) for _, t in teams]
            counts = [role.count(roster) for roster in rosters]
            staged.extend(rosters)
            if None not in counts and day != "2024-01-01":
                x.append(counts)
                train.append(day < "2024")
                y.append(int(teams[0][1].win.iloc[0]))
        for roster in staged:
            role.observe(roster)
    x, y, train = np.asarray(x), np.asarray(y), np.asarray(train)
    role.fit(x[train], y[train])
    probs = role.probabilities(x[~train])
    const = np.repeat(y[train].mean(), (~train).sum())
    return {
        "source": "Myślak and Deja (2015), equation 1 and table 3",
        "side_rule": "ascending team IDs as the released files omit blue/purple designation",
        "availability": "previous dates only; last 30 games, minimum 10 per player; tied modal roles count as no favorite",
        "train": "through 2023; January 1 2024 embargo",
        "eligible_fixtures_before_history_filter": eligible,
        "training_games": int(train.sum()),
        "test_games": int((~train).sum()),
        "coefficients": role.model.coef_[0].tolist(),
        "intercept": float(role.model.intercept_[0]),
        "proportions_of_preferred_assignments": (x[~train].mean(axis=0) / 5).tolist(),
        "test": {
            k: {"log_loss": log_loss(y[~train], p), "accuracy": accuracy_score(y[~train], p > 0.5)}
            for k, p in [("favorite_position_logit", probs), ("train_frequency", const)]
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(
        json.dumps(evaluate(args.data), indent=2) + "\n", encoding="utf-8", newline="\n"
    )
