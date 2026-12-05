# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 GameMatch contributors

"""Grouped unordered-pair holdout for transitive and cyclic payoff matrix completion."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from gamematch.models.ordinal_potential import OrdinalPotential


def evaluate():
    torch.set_num_threads(1)
    records = []
    latent = np.linspace(-1, 1, 15)
    difference = latent[:, None] - latent[None, :]
    angles = np.arange(len(latent)) * (2 * np.pi / len(latent))
    worlds = {
        "transitive": np.sign(difference) * difference**2 / 4,
        "cyclic": 0.7 * np.sin(angles[:, None] - angles[None, :]),
    }
    i, j = np.triu_indices(len(latent), k=1)
    for name, truth in worlds.items():
        for seed in (0, 1, 2):
            test = np.random.default_rng(seed).permutation(len(i))[:21]
            observed = truth.copy()
            observed[i[test], j[test]] = np.nan
            observed[j[test], i[test]] = np.nan
            scores = np.nanmean(observed, axis=1)
            scalar = scores[i[test]] - scores[j[test]]
            forecast = (
                OrdinalPotential(cycles=1, bases=2, hidden=32, epochs=500, seed=seed)
                .fit(observed)
                .payoffs_[i[test], j[test]]
            )
            true = truth[i[test], j[test]]
            records.append(
                {
                    "world": name,
                    "seed": seed,
                    "test_pairs": len(test),
                    "rmse": {
                        k: float(np.sqrt(np.mean((x - true) ** 2)))
                        for k, x in (
                            ("row_mean_difference", scalar),
                            ("ordinal_potential", forecast),
                        )
                    },
                    "sign_accuracy": {
                        k: float(np.mean(np.sign(x) == np.sign(true)))
                        for k, x in (
                            ("row_mean_difference", scalar),
                            ("ordinal_potential", forecast),
                        )
                    },
                }
            )
    return {"players": 15, "cycles": 1, "bases": 2, "width": 32, "epochs": 500, "records": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(evaluate(), indent=2) + "\n", encoding="utf-8", newline="\n")
