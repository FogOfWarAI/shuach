"""GElo Table I, first ATP window: two training years and two prediction years."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from gamematch.models.graph_elo import GraphElo


def evaluate(files):
    seasons = [
        pd.read_csv(path, encoding="latin1").sort_values("tourney_date", kind="stable")
        for path in files
    ]
    for year, season in zip(range(2003, 2007), seasons):
        if (season.tourney_date // 10000).mode().iloc[0] != year:
            raise ValueError("expected ATP season files in ascending order")

    def fixtures(seasons):
        return [
            (str(a), str(b))
            for season in seasons
            for a, b in season[["winner_id", "loser_id"]].itertuples(index=False, name=None)
        ]

    train, test = fixtures(seasons[:2]), fixtures(seasons[2:])
    runs = []
    for seed in range(5):
        model = GraphElo(seed=seed).fit((([a], [b], 1) for a, b in train))
        result = {"seed": seed}
        for name, r in (("elo", model.base), ("gelo", model.ratings)):
            ratings = r.copy()
            new = float(np.mean(list(ratings.values())))
            errors = ties = 0
            for a, b in test:
                left, right = ratings.get(a, new), ratings.get(b, new)
                errors += left < right
                ties += left == right
                change = model.k * (1 - expit(np.log(10) / 400 * (left - right)))
                ratings[a], ratings[b] = left + change, right - change
            result[name] = {"prediction_error": errors / len(test), "equal_predictions": int(ties)}
        runs.append(result)
    return {
        "train_years": [2003, 2004],
        "test_years": [2005, 2006],
        "train": len(train),
        "test": len(test),
        "sha256_seasons": [hashlib.sha256(f.read_bytes()).hexdigest() for f in files],
        "published": {"elo": 0.3422, "gelo": 0.3388},
        "mean_error": {
            name: np.mean([r[name]["prediction_error"] for r in runs]) for name in ("elo", "gelo")
        },
        "runs": runs,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seasons", type=Path, nargs=4)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(json.dumps(evaluate(args.seasons), indent=2) + "\n", encoding="utf-8")
