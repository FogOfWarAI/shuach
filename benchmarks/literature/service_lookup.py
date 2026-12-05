"""SelfAid lookup under simultaneous ring creation, expiration and varying delay."""

import argparse
import json
from pathlib import Path

import numpy as np

from gamematch.matching.service_lookup import Announcement, ServiceDirectory


def run(seed=310):
    rng = np.random.default_rng(seed)
    experiments = []
    for delta in (0.0, 0.2, 3.0):
        agreed, oldest = 0, 0
        for _ in range(128):
            key = int(rng.integers(2**31))
            nodes = list(map(int, rng.choice(2**15, 6, replace=False)))
            first = Announcement(key, nodes[0], tuple(nodes[:3]), 20 + delta)
            second = Announcement(key, nodes[3], tuple(nodes[3:]), 20)
            winners = []
            for replica in range(12):
                d = ServiceDirectory(ttl=30, epsilon=1)
                arrivals = [first, second] if rng.random() < 0.5 else [second, first]
                for t, r in enumerate(arrivals):
                    d.announce(r, t)
                winners.append(d.current(key, 2).origin_key)
            agreed += len(set(winners)) == 1
            oldest += winners[0] == first.origin_key
        experiments.append(
            {
                "runtime_difference": delta,
                "worlds": 128,
                "replicas": 12,
                "replica_agreement": agreed / 128,
                "first_ring_wins": oldest / 128,
            }
        )
    d = ServiceDirectory(ttl=30, epsilon=1)
    d.announce(Announcement(42, 17, (17, 9, 22), 3), 0)
    assigned = [d.lookup(42, 371, 10, rng) for _ in range(12000)]
    return {
        "seed": seed,
        "key_distance": "XOR",
        "two_concurrent_rings": experiments,
        "three_member_loads": [assigned.count(k) for k in (17, 9, 22)],
        "post_expiry_requester_started_ring": d.lookup(42, 371, 30, rng) == 371,
        "scope": "per-replica publication, expiry, simulated lookup and local launch; no network transport or failure detector",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2) + "\n", encoding="utf-8", newline="\n")
