"""Transfer expected-success measurement to Rocket League replay contacts and tagged shots."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MANIFEST = "0f4dde7aaa863d2fafdbc0645a869991693aa12826781651f310106fbeb20b28"
SOURCE = "https://github.com/sertalpbilal/rocket_league_analytics/tree/60bc32c6b0bc1b3e064ccc48a17bd915df13c04f/data/shots"


def read_replays(directory):
    frames, digest = [], hashlib.sha256()
    for path in sorted(directory.glob("*.csv"))[:120]:
        digest.update(
            (path.name + " " + hashlib.sha256(path.read_bytes()).hexdigest() + "\n").encode()
        )
        data = pd.read_csv(path)
        # Distance to each defender is invariant to which team is attacking.
        for player in ["opp_1", "opp_2"]:
            data[player] = np.sqrt(
                sum(
                    (data[f"{player}_pos_{axis}"] - data[f"ball_pos_{axis}"]) ** 2 for axis in "xyz"
                )
            )
        data["nearest_defender"] = data[["opp_1", "opp_2"]].min(axis=1, skipna=False)
        data["lateral"] = data.ball_pos_x.abs()
        data["game"] = path.stem
        data["test"] = hashlib.sha256(path.stem.encode()).digest()[0] % 4 == 0
        frames.append(
            data[
                [
                    "game",
                    "test",
                    "goal",
                    "shot",
                    "distanceToGoal",
                    "lateral",
                    "ball_pos_z",
                    "nearest_defender",
                ]
            ]
        )
    if digest.hexdigest() != MANIFEST:
        raise ValueError("Expected the sorted first 120 replay CSVs at the documented revision")
    return pd.concat(frames, ignore_index=True)


def evaluate(data):
    original_rows = len(data)
    data = data.dropna()
    train, test = data.loc[~data.test], data.loc[data.test]
    assert set(train.game).isdisjoint(test.game)
    pred = {"training_frequency": np.full(len(test), train.goal.mean())}
    for name, cols in {
        "distance": ["distanceToGoal"],
        "geometry": ["distanceToGoal", "lateral", "ball_pos_z", "nearest_defender"],
    }.items():
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300))
        model.fit(train[cols], train.goal)
        pred[name] = model.predict_proba(test[cols])[:, 1]
    return {
        "excluded_incomplete_rows": original_rows - len(data),
        "train_games": int(train.game.nunique()),
        "train_events": len(train),
        "test_games": int(test.game.nunique()),
        "test_events": len(test),
        "test_goals": int(test.goal.sum()),
        "models": {
            k: {
                "log_loss": float(log_loss(test.goal, p)),
                "brier": float(brier_score_loss(test.goal, p)),
                "auc": float(roc_auc_score(test.goal, p)),
            }
            for k, p in pred.items()
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("shots", type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    data = read_replays(args.shots)
    report = {
        "source": SOURCE,
        "manifest_sha256": MANIFEST,
        "all_contacts": evaluate(data),
        "tagged_shots": evaluate(data[data.shot]),
        "scope": "Estimate eventual credited goal at contact using recorded contact state. Score every test contact, and separately train/evaluate on the upstream shot flag, without selecting on goal. Split by replay ID. The same players can recur. This proxy does not recover tactical FPS kill opportunities or causal player value.",
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
