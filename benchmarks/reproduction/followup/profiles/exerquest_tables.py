"""Audit published grouped means and demonstrate paired-test resolution (records 158/177)."""

import argparse
import json
from pathlib import Path

import numpy as np


def evaluate():
    # Chan 2021, tables 5.1 and 5.2. Both datasets define the same nine scales.
    scales = [
        "enjoyment",
        "relatedness",
        "value",
        "choice",
        "pressure",
        "effort",
        "competence",
        "presence",
        "intention",
    ]
    reported = {
        30: [4.59, 4.52, 5.30, 5.81, 2.44, 4.01, 4.39, 4.23, 4.35],
        60: [4.64, 4.29, 4.89, 5.24, 2.22, 3.60, 4.25, 4.17, 4.24],
    }
    matched = {
        30: [5.06, 5.25, 5.37, 6.40, 2.04, 4.36, 4.93, 4.83, 4.67],
        60: [4.10, 4.36, 4.10, 5.43, 2.00, 3.57, 3.62, 3.52, 3.71],
    }
    unmatched = {
        30: [5.06, 4.19, 5.27, 5.55, 2.62, 3.85, 4.14, 3.95, 4.21],
        60: [5.01, 4.25, 5.44, 5.10, 2.38, 3.62, 4.70, 4.62, 4.60],
    }
    results = {}
    for day, n, m in ((30, 5, 11), (60, 7, 10)):
        rows = {}
        for name, a, b, all_mean in zip(scales, matched[day], unmatched[day], reported[day]):
            pooled = np.average([a, b], weights=[n, m])
            rows[name] = {
                "matched_minus_unmatched": round(a - b, 4),
                "pooled_from_groups": float(pooled),
                "printed_pooled": all_mean,
                "consistent_with_rounding": bool(abs(all_mean - pooled) <= 0.0100001),
            }
        results[day] = {"matched_n": n, "unmatched_n": m, "scales": rows}
    return {
        "source": "https://doi.org/10.22215/etd/2021-14932",
        "tables_5_1_and_5_2": results,
        "pilot_resolution": {
            "pairs": 5,
            "participants": 10,
            "smallest_two_sided_exact_signed_rank_p": {
                "five_independent_nonzero_pair_differences": 2 / 2**5,
                "ten_independent_nonzero_participant_differences": 2 / 2**10,
            },
            "interpretation": "Sensitivity of exact sign randomization to independent unit, assuming no zeros or ties. These bounds do not recover the pilot's paired outcomes, observed p-value or participant ICC.",
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.write_text(json.dumps(evaluate(), indent=2) + "\n", encoding="utf8", newline="\n")
