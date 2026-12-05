"""MOVDA on the paper's public NBA source with chronological 70/20/10 partitions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gamematch.models.movda import MOVDA


def evaluate(path):
    df = pd.read_csv(path)
    regular = df.season_id.astype(str).str.startswith("2")
    df = df[regular & df.game_date.str[:4].between("2013", "2023")].dropna(
        subset=["pts_home", "pts_away"]
    )
    df = df.sort_values(["game_date", "game_id"])
    games = [
        (a, b, float(x - y))
        for a, b, x, y in df[["team_id_home", "team_id_away", "pts_home", "pts_away"]].itertuples(
            index=False, name=None
        )
    ]
    split, hold = int(0.7 * len(games)), int(0.9 * len(games))

    def run_fit(k):
        calibration = MOVDA(k=k, weight=0)
        diffs = []
        margins = []
        for a, b, m in games[:split]:
            diff = calibration.difference(a, b)
            diffs.extend([diff, -diff])
            margins.extend([m, -m])
            calibration.update(a, b, float(m > 0), m)
        calibration.fit_margin(diffs, np.tile([1, -1], split), margins)
        return calibration.parameters

    def run(k, w, params):
        model = MOVDA(k=k, weight=w)
        model.parameters = params
        rows = []
        for index, (a, b, m) in enumerate(games):
            p = model.probability(a, b)
            if index >= split:
                pred = (
                    params[0] * np.tanh(params[1] * model.difference(a, b)) + params[2] + params[3]
                )
                rows.append([(p - float(m > 0)) ** 2, (p > 0.5) == (m > 0), abs(pred - m)])
            model.update(a, b, float(m > 0), m, home=1)
        return np.asarray(rows)

    output = {}
    cache = {k: run_fit(k) for k in [8, 16, 24, 32]}
    for label, weights in [("elo", [0]), ("movda", [0.1, 0.5, 1, 1.5, 2, 2.5, 3])]:
        best = None
        for k, params in cache.items():
            for w in weights:
                rows = run(k, w, params)
                tuning = float(rows[: hold - split, 0].mean())
                if best is None or tuning < best[0]:
                    best = (tuning, k, w, rows[hold - split :].mean(axis=0), params)
        tuning, k, w, values, params = best
        output[label] = {
            "k": k,
            "lambda": w,
            "validation_brier": tuning,
            "holdout_brier": values[0],
            "holdout_accuracy": values[1],
            "holdout_margin_mae": values[2],
            "fitted_parameters": params.tolist(),
        }
    return {
        "source": "https://api.kaggle.com/v1/datasets/download/wyattowalsh/basketball/csv%2Fgame.csv?datasetVersionNumber=227",
        "snapshot_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "games": len(games),
        "first_last_dates": [df.game_date.iloc[0], df.game_date.iloc[-1]],
        "train": split,
        "validation": hold - split,
        "test": len(games) - hold,
        "published_games": 13619,
        "published_brier": {"elo": 0.2274, "movda": 0.2258},
        "evaluated": output,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("table", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(json.dumps(evaluate(args.table), indent=2) + "\n", encoding="utf-8")
