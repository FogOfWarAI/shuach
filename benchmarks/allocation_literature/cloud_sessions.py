"""Cloud session-count and rental objectives on paired synthetic network instances."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from gamematch.matching.cloud_sessions import cloud_sessions


def simulate(seed, worlds=64):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(worlds):
        players = rng.uniform(0, 100, (9, 2))
        sites = rng.uniform(0, 100, (3, 2))
        clients = cdist(players, sites)
        backbone = cdist(sites, sites)
        hosts = rng.uniform(3., 7., 3)
        rents = rng.uniform(1., 4., 3)
        args = dict(size=3, render_capacity=2, max_render_ms=60., max_game_ms=95.)
        fixed = rng.permutation(len(players)).reshape(-1, 3)
        plans = [cloud_sessions(clients, backbone, hosts, rents, **args, groups=groups)
                 for groups in (fixed, None)]
        rows.append([(len(plan), sum(s.rental for s in plan)) for plan in plans])
    measures = np.array(rows)
    same = measures[:, 0, 0] == measures[:, 1, 0]
    return {"seed": seed, "worlds": worlds, "equal_count_worlds": int(same.sum()),
            "mean_sessions_fixed": measures[:, 0, 0].mean(),
            "mean_sessions_exact": measures[:, 1, 0].mean(),
            "equal_count_mean_rental_fixed": measures[same, 0, 1].mean() if same.any() else None,
            "equal_count_mean_rental_exact": measures[same, 1, 1].mean() if same.any() else None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = [simulate(seed) for seed in (17, 31, 83)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8", newline="\n")
