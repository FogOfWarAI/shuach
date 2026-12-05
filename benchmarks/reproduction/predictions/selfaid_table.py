"""Revisit SelfAid section 6's 1,000-round size/churn experiments and Table 2."""

import argparse
import json
from pathlib import Path

import numpy as np

SIZES = [10, 20, 50, 70, 100]
CHURN = [0, 2, 4, 8, 16, 32, 64]
PUBLISHED = [
    [19756, 38858, 91480, 123598, 166522],
    [19809, 38937, 91868, 123908, 166843],
    [19856, 39098, 92692, 124683, 166422],
    [19921, 39357, 92334, 124494, 168383],
    [20129, 39647, 95049, 126116, 169007],
    [20274, 39738, 95381, 127137, 164598],
    [20574, 40969, 96643, 129659, 167740],
]


def trial(size, churn, rng):
    # Nodes are ordered by join time. The oldest survivor coordinates.
    ring = list(range(size))
    next_id = size
    failed = None
    categories = dict(monitors=0, failure_reports=0, notifications=0, joins=0)
    rounds = set()
    if churn:
        for window in np.array_split(np.arange(1, 997), churn):
            rounds.add(int(rng.choice(window[1:-1])))
    for t in range(1000):
        if failed is not None:
            coordinator = ring[0]
            watcher = ring[(ring.index(failed) - 1) % len(ring)]
            ring.remove(failed)
            # A watcher reports to a surviving coordinator; a new coordinator
            # broadcasts the failure itself when it was watching the failed node.
            if watcher != ring[0] and coordinator != failed:
                categories["failure_reports"] += 1
            categories["notifications"] += 2 * (len(ring) - 1)  # FNOTIF then FCONF
            categories["joins"] += 2  # PARENT and LAUNCH_CONF for replacement
            ring.append(next_id)
            next_id += 1
            categories["notifications"] += len(ring) - 1  # NNOTIF
            failed = None
        if t in rounds:
            failed = int(rng.choice(ring))
        # In a stable ring each participant monitors one neighbor. A crashed
        # node sends nothing; the live watcher sends its request but gets no ACK.
        categories["monitors"] += 2 * len(ring) if failed is None else 2 * (len(ring) - 1) - 1
    return sum(categories.values())


def evaluate():
    rows = []
    for i, churn in enumerate(CHURN):
        for j, size in enumerate(SIZES):
            results = [trial(size, churn, np.random.default_rng(101 + k)) for k in range(16)]
            rows.append(
                {
                    "ring_size": size,
                    "churn": churn,
                    "published_messages": PUBLISHED[i][j],
                    "simulated_mean": float(np.mean(results)),
                    "simulated_sd": float(np.std(results, ddof=1)),
                }
            )
    return {
        "record": 170,
        "paper": "https://link.springer.com/article/10.1007/s12083-019-00725-3",
        "rounds": 1000,
        "repetitions": 16,
        "seed_start": 101,
        "scope": "One in-flight crash, full initial ring, one monitor request/ACK per live node per round, one-round repair, constant ring target and atomic broadcasts. Source does not provide original traffic timers, startup schedule or random seeds.",
        "rows": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.write_text(json.dumps(evaluate(), indent=2) + "\n", encoding="utf-8")
