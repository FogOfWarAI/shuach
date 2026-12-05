"""Summarize stdout from the authors' unmodified matchmake N benchmarking executable."""

import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path

import numpy as np


def evaluate(archive, log):
    with zipfile.ZipFile(archive) as z:
        code = z.read(next(n for n in z.namelist() if n.endswith("/matchmake.cpp")))
    report = log.read_text(encoding="utf-8")
    rounds = [(int(i), int(n)) for i, n in re.findall(r"Finished run (\d+) out of (\d+)", report)]
    errors = [
        float(x)
        for x in re.findall(
            r"Difference between encrypted update and plaintext update: ([\d.eE+-]+)", report
        )
    ]
    precision = [int(x) for x in re.findall(r"Estimated precision: (\d+) bits", report)]
    if not rounds or rounds[-1] != (len(errors), len(errors)) or len(precision) != len(errors):
        raise ValueError("incomplete reference executable output")
    return {
        "source": "https://github.com/UnoriginalOrigi/mm_elo_HE",
        "source_archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "cpp_sha256": hashlib.sha256(code).hexdigest(),
        "openfhe_version": "1.6.1",
        "security": "HEStd_128_classic",
        "ring_dimension": int(re.search(r"ring dimension (\d+)", report)[1]),
        "multiplicative_depth": int(re.search(r"Multiplicative depth set to: (\d+)", report)[1]),
        "consecutive_updates": len(errors),
        "paper_table_3_updates": 10000,
        "opponents_per_update": 3,
        "k": 16,
        "degree": 50,
        "mean_abs_error": np.mean(errors),
        "max_abs_error": max(errors),
        "per_update_errors": errors,
        "estimated_precision_bits": precision,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("log", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(
        json.dumps(evaluate(args.archive, args.log), indent=2) + "\n", encoding="utf-8"
    )
