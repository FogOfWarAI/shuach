"""Recompute published ExerQuest group totals and rank-test p values (Chan, ch. 5)."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import norm


def evaluate():
    # Table 5.4, ordered R, T, X, M. Source cells are numbers of team events.
    cells = {
        "friendly": {
            "received": [2, 1, 0, 1],
            "both_accepted": [2, 1, 0, 1],
            "initiated": [2, 1, 0, 1],
            "sent": [2, 1, 0, 1],
            "started": [2, 2, 0, 2],
        },
        "competitive": {
            "received": [5, 3, 5, 1],
            "both_accepted": [3, 3, 4, 1],
            "initiated": [3, 6, 6, 1],
            "sent": [3, 6, 6, 0],
            "started": [5, 8, 8, 1],
        },
    }
    totals = {}
    for event in cells["friendly"]:
        v = np.add(cells["friendly"][event], cells["competitive"][event])
        totals[event] = {"matched": int(v[:2].sum()), "unmatched": int(v[2:].sum())}
    # Recover the two-sided normal approximation only, conditional on the published Z.
    z = {
        "received": -1.48,
        "neither_accepted": 0.0,
        "one_accepted": -1.0,
        "both_accepted": -1.65,
        "initiated": -1.34,
        "sent": -1.47,
        "started": -1.48,
        "calories": -0.87,
        "active_days": -1.39,
    }
    return {
        "study": "ExerQuest foundation study, 20 participants, 10 pairs, 60 days",
        "counts_by_format_and_type": cells,
        "type_order": ["R", "T", "X", "M"],
        "counts_by_group": totals,
        "source_discrepancy": "Table 5.4 prints 4 in the total X+M both-accepted cell; the two formats and X and M cells sum to 6.",
        "p_from_reported_z": {key: float(2 * norm.sf(abs(value))) for key, value in z.items()},
        "active_days_reported_median": {"matched": 2, "unmatched": 1.5},
        "limitations": "Challenge events recur within pairs. Rank tests start from published rounded Z; individual exercise-day and survey observations were unavailable.",
        "pilot_2018": {
            "participants": 10,
            "bocce_pairs": 5,
            "scenario_count": 2,
            "pair_composition": {
                "conscientiousness_openness": 2,
                "extraversion_openness": 2,
                "neuroticism_openness": 1,
            },
            "status": "Published composition only. No linked TIPI, IMI or within-player scenario response matrix was released to recompute ICC or paired Wilcoxon.",
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(evaluate(), indent=2) + "\n", encoding="utf-8", newline="\n")
