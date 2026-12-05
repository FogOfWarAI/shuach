"""Run the released GloMatch environment and the EnMatch division heuristic."""

import argparse
import ast
import hashlib
import importlib
import json
import sys
import types
from itertools import combinations, islice
from pathlib import Path

import numpy as np


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def glomatch(root):
    # Upstream imports glomatch.* and embeds the publication machine's data paths.
    package = types.ModuleType("glomatch")
    package.__path__ = [str(root)]
    sys.modules["glomatch"] = package
    settings = importlib.import_module("glomatch.config")
    settings.data_dir = settings.model_dir = str(root / "data")
    simulator = importlib.import_module("glomatch.sim_env")
    conf = dict(
        dataset="ball",
        label="win",
        algo="lr",
        device="cpu",
        num_players=120,
        team_size=3,
        num_features=19,
        num_classes=1,
    )
    env = simulator.MMEnv({**conf, **settings.MODEL_CONFIG["lr"]})
    results = {}
    for policy in ("author_random", "adjacent_sorted"):
        scores = []
        for seed in range(100):
            np.random.seed(seed)
            env.reset()
            sequence = np.random.permutation(120) if policy == "author_random" else np.arange(120)
            for i, action in enumerate(sequence):
                _, reward, done, _ = env.step(action)
                if i % 6 == 5:
                    scores.append(-float(reward))
            assert done
        results[policy] = {"games": len(scores), "mean_absolute_predicted_margin": np.mean(scores)}
    return {
        "commit": "2f18cc50ce507c3ca2a2b7da40dd8f09ddc6d3b8",
        "profile_rows": len(env.data),
        "sha256": {p.name: digest(p) for p in (root / "data").iterdir()},
        "results": results,
    }


def enmatch(root):
    sys.path.insert(0, str(root / "code"))
    strategy = importlib.import_module("script.strategy.division_heuristic")

    # Objective supplied by the upstream strategy API; same formula as
    # SimpleMatchRecEnv.obj_fn with reward_type=linear and use_abs=True.
    def objective(candidates):
        return np.abs(candidates[:, 0].sum(1) - candidates[:, 1].sum(1))

    rows = {}
    for file in sorted((root / "code/dataset").glob("*.csv")):
        n, k = map(int, file.name.split("_")[1:3])
        score = []
        splits = np.array([[0, *other] for other in combinations(range(1, 6), 2)])
        label_optimal = 0
        label_sum_agreement = 0
        np.random.seed(1)
        with file.open("r", encoding="utf8") as f:
            for line in islice(f, 1000):
                pool, labeled, target = line.strip().split("@")
                players = np.fromstring(pool, sep=",", dtype=int)
                allocation = np.array(ast.literal_eval(labeled))
                if sorted(players) != sorted(allocation.ravel()):
                    raise ValueError("published allocation contains inconsistent players")
                total = int(objective(allocation).sum())
                label_sum_agreement += total == int(float(target))
                if n == 6:
                    optimum = np.min(np.abs(2 * players[splits].sum(1) - players.sum()))
                    label_optimal += total == optimum
                _, heuristic = strategy.run(
                    players.copy(), k, objective, n // (2 * k), enumerate_max=10
                )
                random = players.reshape(-1, 2, k)
                score.append([objective(random).sum(), heuristic.sum(), total])
        rows[file.name] = {
            "sha256": digest(file),
            "instances": len(score),
            "comparison": dict(
                zip(
                    ("input_order", "author_division", "published_assignment"),
                    np.mean(score, axis=0),
                )
            ),
            "assignment_cost_equals_published_label": label_sum_agreement,
            "verified_global_optima": int(label_optimal) if n == 6 else None,
        }
    return {"commit": "347a27d2f02fd12835a514269330e2e548c623b1", "results": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("glomatch", "enmatch"))
    parser.add_argument("release", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = {"glomatch": glomatch, "enmatch": enmatch}[args.method](args.release.resolve())
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
