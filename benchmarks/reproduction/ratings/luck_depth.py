"""Posterior skill-depth check on released animal dominance networks (Table I)."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from gamematch.models.luck_depth import LuckDepth


def evaluate(folder):
    published = {
        "dogs": 8.74,
        "monkeys": 6.01,
        "sparrows": 22.92,
        "mice": 26.48,
        "hyenas": 100.58,
        "baboons": 13.19,
    }
    rows = []
    for name, beta in published.items():
        path = folder / (name + ".txt")
        duels = [tuple(line.split()) for line in path.read_text().splitlines() if line.strip()]
        distinct = [(a, b) for a, b in duels if a != b]
        model = LuckDepth().fit(distinct, seed=20261206, warmup=500, draws=2000)
        rows.append(
            {
                "network": name,
                "matches": len(distinct),
                "self_comparisons": len(duels) - len(distinct),
                "entities": len(model.index),
                "posterior_depth_median": float(np.median(model.beta)),
                "posterior_depth_mean": float(np.mean(model.beta)),
                "posterior_depth_95_percentiles": np.quantile(model.beta, [0.025, 0.975]).tolist(),
                "published_depth": beta,
                "posterior_luck_mean": float(np.mean(model.alpha)),
                "acceptance_fraction": model.acceptance,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("match_lists", type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    args.output.write_text(
        json.dumps(evaluate(args.match_lists), indent=2) + "\n", encoding="utf-8"
    )
