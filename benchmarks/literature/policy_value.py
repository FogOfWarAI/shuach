"""Two-stage policy-value experiment following Stacked Calibration, using NBA balance."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from margin_and_lobbies import DIGEST
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from gamematch.evaluation.stacked_calibration import StackedCalibration


def evaluate(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("incorrect NBA archive")
    df = pd.read_csv(path)
    games = df[(df.lg_id == "NBA") & (df._iscopy == 0)]
    x = games[["elo_i", "opp_elo_i", "is_playoffs"]].copy()
    x["home"] = games.game_location.map({"H": 1, "A": -1, "N": 0})
    y = -np.abs(games.pts - games.opp_pts)
    earlier = games.year_id < 2005
    truth = HistGradientBoostingRegressor(random_state=0).fit(x[earlier], y[earlier])
    population = x[~earlier].to_numpy()
    truth_value = truth.predict(x[~earlier])
    errors = {name: [] for name in ("direct", "linear", "rbf", "is", "dr")}
    for seed in range(32):
        rng = np.random.default_rng(seed)
        train, valid = [rng.integers(len(population), size=n) for n in (5000, 3000)]
        model = DecisionTreeRegressor(max_depth=8, min_samples_leaf=5, random_state=seed)
        model.fit(population[train], truth_value[train] + rng.normal(0, 3, len(train)))
        raw = model.predict(population)
        v_y = truth_value[valid] + rng.normal(0, 3, len(valid))
        calibrated = {
            method: StackedCalibration(method, seed=seed).fit(raw[valid], v_y)
            for method in ("linear", "rbf")
        }
        pools = rng.integers(len(population), size=(3000, 10))
        best = raw[pools].argmax(1)
        picked = pools[np.arange(len(pools)), best]
        # Uniform behavior policy, deterministic target policy, known logging probability.
        logged = rng.integers(10, size=len(pools))
        observed = pools[np.arange(len(pools)), logged]
        reward = truth_value[observed] + rng.normal(0, 3, len(pools))
        importance = 10 * (best == logged)
        estimates = {
            "direct": raw[picked],
            "is": importance * reward,
            "dr": raw[picked] + importance * (reward - raw[observed]),
        }
        estimates.update({k: m.predict(raw[picked]) for k, m in calibrated.items()})
        for k, v in estimates.items():
            errors[k].append(v.mean() - truth_value[picked].mean())
    return {
        "seed_count": 32,
        "evaluation_pools_per_seed": 3000,
        "candidates": 10,
        "reward": "negative final point gap under an NBA-trained simulator",
        "value_error": {
            k: {"bias": float(np.mean(e)), "rmse": float(np.mean(np.square(e)) ** 0.5)}
            for k, e in errors.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nba_csv", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        result = evaluate(args.nba_csv)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
