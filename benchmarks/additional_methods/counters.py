# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 GameMatch contributors

"""Fit Elo-RCC against scalar Elo with the same observed outcomes in known cyclic worlds."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from gamematch.models.elo_rcc import EloRCC
from gamematch.models.ratings import TeamElo


def evaluate():
    result = []
    for cyclicity in (0, 0.3):
        for seed in range(5):
            rng = np.random.default_rng(seed)
            classes = rng.permutation(np.repeat(np.arange(3), 3))
            scalar = rng.uniform(-0.06, 0.06, size=9)
            pairs = list(combinations(range(9), 2))
            true = [
                0.5 + scalar[a] - scalar[b] + cyclicity * (0, 1, -1)[(classes[a] - classes[b]) % 3]
                for a, b in pairs
            ]
            elo = TeamElo(k=0.1)
            # Adapt residual learning speed to this short simulation's 12,000 updates.
            counter = EloRCC(k=0.1, residual_rate=0.025, category_rate=0.03, seed=seed)
            for i in rng.integers(len(pairs), size=12000):
                a, b = pairs[i]
                y = int(rng.random() < true[i])
                counter.update(a, b, y)
                elo.update(((a,), (b,)), 2 * y)
            predictions = {
                "elo": [1 / (1 + np.exp(-elo.features(((a,), (b,))))) for a, b in pairs],
                "elo_rcc": [counter.probability(a, b) for a, b in pairs],
            }
            result.append(
                {
                    "seed": seed,
                    "cyclicity": cyclicity,
                    "probability_rmse": {
                        k: float(np.mean((np.array(p) - true) ** 2) ** 0.5)
                        for k, p in predictions.items()
                    },
                }
            )
    return {"worlds": result, "train_per_world": 12000, "evaluation_pairs_per_world": 36}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(evaluate(), indent=2) + "\n", encoding="utf-8", newline="\n")
