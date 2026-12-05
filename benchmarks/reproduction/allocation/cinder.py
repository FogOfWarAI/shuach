"""Cinder figure 14 sensitivity at the published 140-million-comparison scale."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from gamematch.matching.cinder import Cinder


def run(repeats=140_000_000):
    model = Cinder(0, 30000, 30, 150)
    rng = np.random.default_rng(2602)
    outcomes = {}
    for name, cdf in (
        ("uniform", model.edges / 30000),
        ("clipped_normal", ndtr((model.edges - 15000) / 5000)),
    ):
        # Binning before sampling preserves exactly the distribution of bucket
        # indices. Uniform order statistics are independent for the two lobbies.
        histogram = np.zeros(146, dtype=np.int64)
        for start in range(0, repeats, 200000):
            batch = min(repeats - start, 200000)
            draws = rng.random((batch, 2, 5))
            buckets = np.searchsorted(cdf, draws).astype(np.int16)
            buckets.sort(axis=2)
            cost = np.abs(buckets[:, 0] - buckets[:, 1]).sum(axis=1)
            histogram += np.bincount(cost, minlength=len(histogram))
        outcomes[name] = {
            "mode": int(np.argmax(histogram)),
            "histogram": histogram.tolist(),
            "mean": float(np.arange(len(histogram)) @ histogram / repeats),
        }
    return {
        "pairs_per_assumed_distribution": repeats,
        "seed": 2602,
        "lobby_size_assumed": 5,
        "scale": [0, 30000],
        "buckets": 30,
        "minimum_width": 150,
        "normal_sigma": 5000,
        "results": outcomes,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2) + "\n", encoding="utf8")
