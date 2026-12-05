# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 GameMatch contributors

"""Measure candidate recall and quantization spill on pools sampled from Lichess ratings."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import zstandard

from gamematch.matching.fenwick import FenwickQueue

ARCHIVE_SHA256 = "aa40b3671fa3cf1072eb182892cd90b0e1e003a4a5943492f64b77e7f3fd1635"


def ratings(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("expected official Lichess January 2013 standard rated archive")
    observed = {}
    record = {}
    with (
        path.open("rb") as raw,
        io.TextIOWrapper(
            zstandard.ZstdDecompressor().stream_reader(raw), encoding="utf-8"
        ) as stream,
    ):
        for line in stream:
            if line.startswith("["):
                key, value = line.rstrip()[1:-1].split(" ", 1)
                record[key] = value[1:-1]
            elif record and not line.strip():
                if record.get("TimeControl") in {"180+0", "300+0"}:
                    for side in ("Black", "White"):
                        name, rating = record[side].casefold(), record[side + "Elo"]
                        if name not in {"", "?", "-", "anonymous"} and rating.isdecimal():
                            observed.setdefault(name, int(rating))
                record = {}
    return np.array(list(observed.values()))


def evaluate(path):
    pop = ratings(path)
    result = {}
    for width in (1, 10, 25, 100):
        rng = np.random.default_rng(20261205)
        extra = total = exact = errors = 0
        for _ in range(40):
            pool = rng.choice(pop, 256, replace=False)
            index = FenwickQueue(0, int(pop.max()), width)
            for ticket, strength in enumerate(pool):
                index.add(ticket, strength)
            for query in rng.choice(pop, 40, replace=False):
                lo, hi = int(query - 25), int(query + 25)
                truth = int(np.count_nonzero((pool >= lo) & (pool <= hi)))
                bucket_count = index.count(lo, hi, exact=False)
                total += bucket_count
                extra += bucket_count - truth
                exact += truth
                expected = np.argsort(np.abs(pool - query), kind="stable")[:5].tolist()
                errors += int(index.count(lo, hi) != truth or index.nearest(query, 5) != expected)
        result[width] = {
            "exact_eligible": exact,
            "bucket_eligible": total,
            "outside_window": extra,
            "outside_share": extra / total,
            "queries_disagreeing_with_oracle": errors,
        }
    return {
        "archive_sha256": ARCHIVE_SHA256,
        "named_accounts": len(pop),
        "pools": 40,
        "queue_size": 256,
        "queries_per_pool": 40,
        "half_window": 25,
        "results": result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(evaluate(args.archive), indent=2) + "\n", encoding="utf-8", newline="\n"
    )
