"""Estimate subsequent team form from recorded events visible by minute fifteen."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from minute_calibration import TYPES, event_inputs
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error
from threadpoolctl import threadpool_limits

from gamematch.models.telemetry_evidence import later_record, team_evidence_models


def examples(anchors, counts):
    matches = anchors.groupby(["game_id", "team_id"]).agg(
        date=("date", "first"),
        win=("win", "first"),
        unique_wins=("win", "nunique"),
        players=("player_id", "nunique"),
    )
    matches = matches[(matches.players == 5) & (matches.unique_wins == 1)]
    valid = matches.groupby(level=0).win.agg(["size", "sum"])
    matches = matches[
        matches.index.get_level_values(0).isin(
            valid.index[(valid["size"] == 2) & (valid["sum"] == 1)]
        )
    ]
    matches = matches.join(counts).fillna({k: 0 for k in TYPES}).reset_index()
    matches["day"] = matches.date.str[:10]
    matches = matches.sort_values(["date", "game_id"])
    samples = []
    for (year, _), games in matches.groupby([matches.day.str[:4], "team_id"]):
        if year not in ("2022", "2023", "2024"):
            continue
        days = games.day.to_numpy()
        wins = games.win.to_numpy()
        features = games[TYPES].to_numpy()
        # Use the first fixture on the date as anchor. All ten label games must
        # be on later dates within this year; current-game outcomes never enter X.
        for i, fraction in later_record(days, wins):
            samples.append((year, features[i], fraction))
    return samples


def evaluate(root):
    samples = examples(*event_inputs(root))
    data = pd.DataFrame(samples, columns=["year", "features", "target"])
    train, test = data[data.year < "2024"], data[data.year == "2024"]
    x, y = np.stack(train.features), train.target.to_numpy()
    hold, truth = np.stack(test.features), test.target.to_numpy()
    decisive = truth != 0.5

    def score(p):
        return {
            "mae": mean_absolute_error(truth, p),
            "balanced_accuracy_on_unequal_records": balanced_accuracy_score(
                truth[decisive] > 0.5, p[decisive] > 0.5
            ),
        }

    metrics = {"training_median": score(np.full(len(truth), np.median(y)))}
    with threadpool_limits(limits=2):
        for name, model in team_evidence_models(42).items():
            model.fit(x, y)
            metrics[name] = score(np.clip(model.predict(hold), 0, 1))
    return {
        "seed": 42,
        "training_team_days": len(y),
        "test_team_days": len(truth),
        "binary_test_team_days": int(decisive.sum()),
        "feature_clock_seconds": 900,
        "target": "win fraction of next ten games on later dates within the same year",
        "features": TYPES,
        "metrics": metrics,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(evaluate(args.data), indent=2) + "\n", encoding="utf-8", newline="\n"
    )
