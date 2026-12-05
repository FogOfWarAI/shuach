"""GElo Table I: ten overlapping four-season ATP windows, five embedding seeds apiece."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from gamematch.models.graph_elo import GraphElo


def run(task):
    start, root = task
    seasons = []
    hashes = []
    for year in range(start, start + 4):
        path = root / f"atp_matches_{year}.csv"
        frame = pd.read_csv(path, encoding="latin1").sort_values("tourney_date", kind="stable")
        if (frame.tourney_date // 10000).mode().iat[0] != year:
            raise ValueError(path)
        seasons.append(
            [
                (str(a), str(b))
                for a, b in frame[["winner_id", "loser_id"]].itertuples(index=False, name=None)
            ]
        )
        hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
    train = seasons[0] + seasons[1]
    test = seasons[2] + seasons[3]
    results = []
    for seed in range(5):
        model = GraphElo(seed=seed).fit(([a], [b], 1) for a, b in train)
        scores = {}
        for name, initial in (("elo", model.base), ("gelo", model.ratings)):
            r = initial.copy()
            new = float(np.mean(list(r.values())))
            errors = ties = 0
            for a, b in test:
                left, right = r.get(a, new), r.get(b, new)
                errors += left < right
                ties += left == right
                change = model.k * (1 - expit(np.log(10) / 400 * (left - right)))
                r[a], r[b] = left + change, right - change
            scores[name] = {
                "errors": int(errors),
                "equal_predictions": int(ties),
                "error_rate": errors / len(test),
            }
        results.append(scores)
    return {
        "first_train_year": start,
        "files_sha256": hashes,
        "train": len(train),
        "test": len(test),
        "runs": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seasons", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        windows = list(pool.map(run, [(s, a.seasons) for s in range(2003, 2013)]))
    report = {
        "published_mean": {"elo": 0.3319, "gelo": 0.3263},
        "windows": windows,
        "mean_window_errors": {
            n: np.mean([r[n]["error_rate"] for w in windows for r in w["runs"]])
            for n in ("elo", "gelo")
        },
    }
    a.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
