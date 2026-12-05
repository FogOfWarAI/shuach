"""Stacked Calibration on a changing queue with outcomes simulated from historical LoL."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVR
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pandaskill"))
from replay import read  # noqa: E402

from gamematch.evaluation.stacked_calibration import StackedCalibration  # noqa: E402


def features(players):
    return np.abs(players[..., :5, :].mean(axis=-2) - players[..., 5:, :].mean(axis=-2))


def source(data, seed):
    rows = read(data)
    fields = ["win", "kda", "gold_per_minute"]
    daily = (
        rows.assign(day=rows.date.str[:10], n=1).groupby(["player_id", "day"])[fields + ["n"]].sum()
    )
    history = daily.groupby(level=0).cumsum() - daily
    history = history[fields].div(history.n.clip(lower=1), axis=0).add_prefix("prior_")
    rows = rows.assign(day=rows.date.str[:10]).join(history, on=["player_id", "day"])
    earlier = (rows.date < "2022").to_numpy().reshape(-1, 10)[:, 0]
    profiles = rows[history.columns].to_numpy().reshape(-1, 10, len(fields))
    scale = StandardScaler().fit(profiles[earlier].reshape(-1, len(fields)))
    profiles = scale.transform(profiles.reshape(-1, len(fields))).reshape(profiles.shape)
    kills = rows.player_kills.to_numpy().reshape(-1, 2, 5).sum(-1)
    outcomes = 1 - np.abs(np.log((kills[:, 0] + 1) / (kills[:, 1] + 1)))
    truth = HistGradientBoostingRegressor(
        max_leaf_nodes=127, min_samples_leaf=4, max_iter=130, l2_regularization=0, random_state=seed
    )
    truth.fit(features(profiles[earlier]), outcomes[earlier])
    pool = profiles[~earlier].reshape(-1, len(fields))
    sample = np.random.default_rng(seed).choice(len(pool), 100_000, replace=False)
    return truth, pool[sample], int(earlier.sum())


class Queue:
    def __init__(self, pool, seed):
        self.rng = np.random.default_rng(seed)
        self.pool = pool
        self.profiles = pool[self.rng.integers(len(pool), size=200)].copy()
        self.age = np.zeros(200, dtype=int)
        self.overflow = 0

    def draw(self, count):
        forced = np.flatnonzero(self.age >= 20)
        if len(forced) > 10:
            self.overflow += 1
            forced = forced[np.argsort(-self.age[forced], kind="stable")[:10]]
        if len(forced) == 10:
            slots = np.tile(forced, (count, 1))
        else:
            keys = self.rng.random((count, 200))
            keys[:, forced] = -1
            slots = np.argpartition(keys, 9, axis=1)[:, :10]
        slots = np.take_along_axis(slots, self.rng.random(slots.shape).argsort(axis=1), axis=1)
        return slots, features(self.profiles[slots])

    def replace(self, slots):
        self.age += 1
        self.age[slots] = 0
        self.profiles[slots] = self.pool[self.rng.integers(len(self.pool), size=10)]


def evaluate(data, seed=41):
    rng = np.random.default_rng(seed)
    truth, profiles, source_games = source(data, seed)
    queue = Queue(profiles, seed)
    # For a uniform policy a single draw is distributed as the uniformly selected arm.
    logged = np.empty((75_000, profiles.shape[1]))
    for i in range(len(logged)):
        slots, x = queue.draw(1)
        logged[i] = x[0]
        queue.replace(slots[0])
    clean = truth.predict(logged)
    sigma = 0.1 * clean[:50_000].std()
    reward = clean + rng.normal(0, sigma, len(clean))
    methods = {
        "ridge": Ridge(),
        "boosting": HistGradientBoostingRegressor(random_state=seed),
        "forest": RandomForestRegressor(n_estimators=24, min_samples_leaf=20, random_state=seed),
        "knn": KNeighborsRegressor(n_neighbors=24),
        "linear_svr": LinearSVR(dual=False, loss="squared_epsilon_insensitive", random_state=seed),
    }
    # Store only the three derived features for each arm. Behavior trajectories
    # advance with the actual uniformly logged roster, including forced entrants.
    test = np.empty((25_000, 50, profiles.shape[1]), dtype=np.float32)
    actions = rng.integers(50, size=len(test))
    for i, selected in enumerate(actions):
        slots, test[i] = queue.draw(50)
        queue.replace(slots[selected])
    index = np.arange(len(test))
    observed_x = test[index, actions]
    observed = truth.predict(observed_x) + rng.normal(0, sigma, len(test))
    metrics = {}
    for name, predictor in methods.items():
        predictor.fit(logged[:50_000], reward[:50_000])
        valid = predictor.predict(logged[50_000:])
        calibrators = {
            form: StackedCalibration(form, seed=seed).fit(valid, reward[50_000:])
            for form in ("linear", "rbf")
        }
        pred = np.vstack(
            [
                predictor.predict(block.reshape(-1, profiles.shape[1])).reshape(-1, 50)
                for block in np.array_split(test, 50)
            ]
        )
        selected = pred.argmax(1)
        direct = pred[index, selected]
        target = truth.predict(test[index, selected])
        weight = 50 * (actions == selected)
        estimates = {
            "direct": direct,
            "is": weight * observed,
            "dr": direct + weight * (observed - pred[index, actions]),
        }
        estimates.update({k: cal.predict(direct) for k, cal in calibrators.items()})
        # A separate trajectory includes policy-induced changes in future queue membership.
        policy_queue = Queue(profiles, seed + 1)
        own = []
        for _ in range(500):
            slots, x = policy_queue.draw(50)
            choice = predictor.predict(x).argmax()
            own.append(x[choice])
            policy_queue.replace(slots[choice])
        metrics[name] = {
            "uniform_action_matches": int((weight > 0).sum()),
            "truth_on_logging_contexts": target.mean(),
            "bias_on_logging_contexts": {k: v.mean() - target.mean() for k, v in estimates.items()},
            "own_policy_500_step_value": truth.predict(np.asarray(own)).mean(),
        }
    return {
        "seed": seed,
        "source_games": source_games,
        "profile_snapshots": len(profiles),
        "train": 50_000,
        "validation": 25_000,
        "test": len(test),
        "candidates": 50,
        "queue": 200,
        "force_at": 20,
        "oldest_first_capacity_overflows": queue.overflow,
        "noise_sd": sigma,
        "model_results": metrics,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    with threadpool_limits(limits=2):
        result = evaluate(a.data)
    a.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
