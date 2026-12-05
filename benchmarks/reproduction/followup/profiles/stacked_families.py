"""Re-evaluate the five published model families on the SHUACH LoL queue simulation."""

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from scipy.stats import ttest_rel
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet
from sklearn.neural_network import MLPRegressor
from threadpoolctl import threadpool_limits
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "profiles"))
from dynamic_calibration import Queue, source

from gamematch.evaluation.stacked_calibration import StackedCalibration


class Maxout:
    def __init__(self, width, seed):
        torch.manual_seed(seed)
        self.width = width
        self.hidden = nn.Linear(3, 2 * width)
        self.output = nn.Linear(width, 1)
        self.rng = np.random.default_rng(seed)

    def score(self, x, training):
        h = self.hidden(x).reshape(-1, self.width, 2).max(2).values
        return self.output(nn.functional.dropout(h, 0.5, training)).squeeze(1)

    def fit(self, x, y):
        opt = torch.optim.Adam([*self.hidden.parameters(), *self.output.parameters()], lr=0.003)
        x, y = torch.FloatTensor(x), torch.FloatTensor(y)
        for _ in range(12):
            for idx in np.array_split(self.rng.permutation(len(y)), max(1, len(y) // 512)):
                opt.zero_grad()
                ((self.score(x[idx], True) - y[idx]) ** 2).mean().backward()
                opt.step()
        return self

    def predict(self, x):
        with torch.no_grad():
            return np.concatenate(
                [self.score(batch, False).numpy() for batch in torch.FloatTensor(x).split(16384)]
            )


def evaluate(data):
    seed = 62
    rng = np.random.default_rng(seed)
    truth, pool, source_games = source(data, seed)
    q = Queue(pool, seed)
    log = []
    for _ in range(75000):
        slots, x = q.draw(1)
        log.append(x[0])
        q.replace(slots[0])
    log = np.asarray(log)
    clean = truth.predict(log)
    sd = 0.1 * clean[:50000].std()
    reward = clean + rng.normal(0, sd, len(clean))
    actions = rng.integers(50, size=25000)
    test = []
    for arm in actions:
        slots, x = q.draw(50)
        test.append(x)
        q.replace(slots[arm])
    test = np.array(test, dtype=np.float32)
    ids = np.arange(len(test))
    observed = truth.predict(test[ids, actions]) + rng.normal(0, sd, len(test))
    output = []
    for run in range(3):
        seed_i = seed + run
        width = int(rng.integers(12, 49))
        depth = int(rng.integers(4, 11))
        alpha = float(10 ** rng.uniform(-6, -2))
        models = {
            "elastic_net": ElasticNet(alpha=alpha, l1_ratio=0.4),
            "forest": RandomForestRegressor(n_estimators=48, max_depth=depth, random_state=seed_i),
            "boosted_trees": HistGradientBoostingRegressor(
                max_iter=75, max_depth=depth, random_state=seed_i
            ),
            "mlp": MLPRegressor(hidden_layer_sizes=(width,), max_iter=75, random_state=seed_i),
            "maxout": Maxout(width, seed_i),
        }
        for name, model in models.items():
            model.fit(log[:50000], reward[:50000])
            valid = model.predict(log[50000:])
            p = np.concatenate(
                [
                    model.predict(block.reshape(-1, 3)).reshape(-1, 50)
                    for block in np.array_split(test, 50)
                ]
            )
            arm = p.argmax(1)
            direct = p[ids, arm]
            truth_mean = truth.predict(test[ids, arm]).mean()
            w = 50 * (arm == actions)
            estimates = {
                "DM": direct.mean(),
                "IS": (w * observed).mean(),
                "DR": (direct + w * (observed - p[ids, actions])).mean(),
            }
            for form in ("linear", "rbf"):
                estimates[form] = (
                    StackedCalibration(form, seed=seed_i)
                    .fit(valid, reward[50000:])
                    .predict(direct)
                    .mean()
                )
            output.append(
                {
                    "family": name,
                    "draw": run,
                    "draw_parameters": {"width": width, "depth": depth, "alpha": alpha},
                    "true_mean_on_logging_contexts": float(truth_mean),
                    "estimates": {k: float(v) for k, v in estimates.items()},
                    "squared_policy_value_error": {
                        k: float((v - truth_mean) ** 2) for k, v in estimates.items()
                    },
                }
            )
    keys = output[0]["estimates"]
    arrays = {k: np.array([v["squared_policy_value_error"][k] for v in output]) for k in keys}
    return {
        "train": 50000,
        "validation": 25000,
        "test": 25000,
        "arms": 50,
        "queue": 200,
        "seed": seed,
        "source_games": source_games,
        "target": "External LoL-calibrated simulator on logged contexts. Candidate compositions and rewards are simulated.",
        "draws": output,
        "mean_squared_value_error": {k: v.mean() for k, v in arrays.items()},
        "paired_t_p_unadjusted_exploratory": {
            a + "/" + b: ttest_rel(arrays[a], arrays[b]).pvalue for a, b in combinations(keys, 2)
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        result = evaluate(a.data)
    a.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n"
    )
