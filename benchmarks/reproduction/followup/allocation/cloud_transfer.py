"""Jointly group queued clients and choose a hosting site using measured Atlas RTT."""

import argparse
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(directory):
    manifest = Path(__file__).resolve().parents[2] / "profiles/atlas-latency.json"
    expected = json.loads(manifest.read_text())["input_sha256"]
    tables = defaultdict(dict)
    for name, sha in expected.items():
        if not name.startswith("rtt-"):
            continue
        _, target, day = Path(name).stem.split("-")
        raw = (directory / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError(f"Atlas snapshot differs: {name}")
        readings = defaultdict(list)
        for event in json.loads(raw):
            rtt = [packet["rtt"] for packet in event.get("result", []) if packet.get("rtt", 0) > 0]
            if event.get("af") == 4 and rtt:
                readings[event["prb_id"]].append(np.median(rtt))
        for src, values in readings.items():
            tables[int(day)][src, int(target)] = np.median(values)
    return tables


def run(directory):
    data = load(directory)
    common = set(data[1]) & set(data[2])
    anchors = sorted({s for _, s in common})
    # Choose the three servers with the largest common complete set of probes.
    # Filtering uses edge availability only; no held-out RTT enters optimization.
    available = sorted({p for p, _ in common})
    triples = {
        ss: [p for p in available if all((p, s) in common for s in ss)]
        for ss in itertools.combinations(anchors, 3)
    }
    hosts = max(triples, key=lambda ss: len(triples[ss]))
    probes = triples[hosts]
    assert len(probes) >= 12
    groups = np.array([[0, *c] for c in itertools.combinations(range(1, 12), 5)])
    complement = np.array([sorted(set(range(12)) - set(g)) for g in groups])
    assignments = list(itertools.permutations(range(3), 2))
    tails = {
        k: [] for k in ("fifo_best_distinct_servers", "joint_groups_and_servers", "heldout_oracle")
    }
    rng = np.random.default_rng(199)
    prices = np.array([1, 2, 3])
    schedule_prices = prices[np.array(assignments)]
    deadlines = (100, 150, 200, 250)
    capacity_results = {str(limit): defaultdict(list) for limit in deadlines}
    for _ in range(100):
        pool = rng.choice(probes, 12, replace=False)

        def costs(day):
            a = np.array([[data[day][p, s] for s in hosts] for p in pool])
            left = a[groups].max(axis=1)
            right = a[complement].max(axis=1)
            return np.stack(
                [np.stack([left[:, s], right[:, t]], axis=1) for s, t in assignments], axis=1
            )

        train_sessions, test_sessions = costs(1), costs(2)
        train = train_sessions.max(axis=-1)
        test = test_sessions.max(axis=-1)
        baseline = np.argmin(train[0])  # first six versus second six, same host-selection objective
        joint = np.unravel_index(train.argmin(), train.shape)
        tails["fifo_best_distinct_servers"].append(test[0, baseline])
        tails["joint_groups_and_servers"].append(test[joint])
        tails["heldout_oracle"].append(test.min())
        for limit in deadlines:
            for arm, subset in (("fifo", slice(0, 1)), ("joint", slice(None))):
                eligible = train_sessions[subset] <= limit
                # Serve as many sessions as possible, then minimize total rental.
                # Only projected feasible sessions are launched and incur cost.
                n_sessions = eligible.sum(axis=-1)
                fees = (eligible * schedule_prices).sum(axis=-1)
                utility = 10 * n_sessions - fees
                idx = np.unravel_index(utility.argmax(), utility.shape)
                launched = eligible[idx]
                met = (test_sessions[subset][idx] <= limit) & launched
                capacity_results[str(limit)][arm].append(
                    [int(launched.sum()), int(met.sum()), int(fees[idx])]
                )
    return dict(
        protocol="day 1 selects groups and servers, day 2 scores measured worst client RTT",
        anchor_ids=hosts,
        eligible_probe_ids=probes,
        seed=199,
        queues=100,
        group_size=6,
        partitions=len(groups),
        distinct_server_choices=len(assignments),
        assumed_rent_per_host=prices.tolist(),
        capacity_result_columns=[
            "mean_sessions_launched",
            "mean_sessions_meeting_next_day_rtt",
            "mean_rent_units",
        ],
        deadline_results={
            limit: {k: np.mean(v, axis=0).tolist() for k, v in arms.items()}
            for limit, arms in capacity_results.items()
        },
        mean_worst_client_ms={k: float(np.mean(v)) for k, v in tails.items()},
        paired_queue_worst_client_ms={k: np.asarray(v).tolist() for k, v in tails.items()},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("atlas_directory", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(run(a.atlas_directory), indent=2) + "\n", encoding="utf8")
