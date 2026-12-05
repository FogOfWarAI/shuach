"""Synthetic checks of personality pair composition and offline latency ranking."""

import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from gamematch.matching.exergame import compose_pairs, orientation
from gamematch.matching.network_coordinates import GeographicLatency


def pairing_experiment():
    # Six task-oriented, six relationship-oriented and eight other participants.
    wanted = [("task", "task")] * 2 + [("relationship", "relationship")] * 2
    wanted += [("task", "relationship")] * 2 + [("other", "other")] * 4
    types = ["task"] * 6 + ["relationship"] * 6 + ["other"] * 8
    fixture, _ = compose_pairs(types, wanted)
    filled, random_cells = [], []
    for seed in range(100):
        rng = np.random.default_rng(seed)
        cohort = orientation(rng.normal(size=(20, 5)))
        pairs, _ = compose_pairs(cohort, wanted, seed)
        random = rng.permutation(20).reshape(10, 2)
        # Count requested cells filled, allowing a permutation of the ten pairs.
        quota = Counter(tuple(sorted(cell)) for cell in wanted)
        observed = Counter(tuple(sorted(cohort[pair])) for pair in random)
        filled.append(len(pairs))
        random_cells.append(sum((quota & observed).values()))
    return {
        "reference_quota": len(fixture),
        "simulated_cohorts": len(filled),
        "mean_filled_of_ten": np.mean(filled),
        "random_mean_filled": np.mean(random_cells),
    }


def network_experiment():
    rows = []
    for seed in range(8):
        rng = np.random.default_rng(seed)
        n = 48
        locations = np.column_stack((rng.uniform(-55, 55, n), rng.uniform(-170, 170, n)))
        groups = rng.integers(0, 6, n)
        fixed = GeographicLatency(locations, groups, ms_per_radian=130.0)
        fitted = GeographicLatency(locations, groups, ms_per_radian=130.0)
        access = rng.uniform(6, 52, n)
        latent = fixed.initial + rng.normal(0, 0.08, (n, 3))
        latent /= np.linalg.norm(latent, axis=1, keepdims=True)
        targets = 130 * np.arccos(np.clip(latent @ latent.T, -1, 1)) + access[:, None] + access
        edges = np.array(list(combinations(range(n), 2)))
        order = rng.permutation(len(edges))
        train, test = edges[order[:700]], edges[order[700:]]
        for a, b in train:
            fitted.observe(a, b, np.median(targets[a, b] + rng.normal(0, 4, 5)))

        def errors(model):
            return np.array([abs(model.predict(a, b) - targets[a, b]) for a, b in test])

        def host_cost(model):
            selected = []
            for a in range(n):
                hosts = [j if i == a else i for i, j in test if i == a or j == a]
                if len(hosts) >= 3:
                    top = sorted(hosts, key=lambda b: model.predict(a, b))[:3]
                    selected.append(np.min(targets[a, top]) - np.min(targets[a, hosts]))
            return float(np.mean(selected))

        rows.append(
            {
                "seed": seed,
                "geography_mae_ms": errors(fixed).mean(),
                "adaptation_mae_ms": errors(fitted).mean(),
                "geography_top3_excess_ms": host_cost(fixed),
                "adaptation_top3_excess_ms": host_cost(fitted),
            }
        )
    return {
        "endpoints": n,
        "training_edges_per_world": len(train),
        "heldout_edges_per_world": len(test),
        "worlds": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = {"personality": pairing_experiment(), "latency": network_experiment()}
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
