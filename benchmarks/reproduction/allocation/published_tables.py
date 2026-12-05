"""Recompute results that the authors published at participant or fold level."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr


def participant_table():
    # Villar and León, Table 2. Columns follow participants 1 through 6.
    profiles = {
        "conqueror": [8.4, 4.6, 7.4, 6.4, 3.6, 3.0],
        "manager": [10, 7.8, 9, 3.2, 5.2, 9.4],
        "wanderer": [6.8, 7.8, 4.2, 9.6, 8.4, 6.2],
        "participant": [6.8, 9.4, 7.4, 8, 6.8, 4.6],
    }
    interactions = {
        "look": [5, 8, 8, 8, 10, 8],
        "pick": [5, 8, 7, 2, 7, 8],
        "drop": [4, 5, 4, 2, 4, 6],
        "inspect": [10, 8, 24, 8, 8, 29],
        "throw": [0, 0, 0, 0, 0, 1],
        "bad_idea": [0, 0, 2, 0, 0, 1],
        "good_idea": [3, 2, 3, 0, 2, 4],
        "bad_use": [1, 0, 3, 0, 0, 1],
        "good_use": [2, 1, 3, 0, 1, 2],
        "open": [7, 6, 11, 0, 4, 13],
        "close": [0, 1, 0, 0, 0, 0],
    }
    return {
        trait: {
            action: dict(zip(("r", "two_sided_p"), pearsonr(values, counts)))
            for action, counts in interactions.items()
        }
        for trait, values in profiles.items()
    }


def run():
    # Preserve the rows' direction; the published Diamond/Crimson and
    # Crimson/Iridescent rows are asymmetric.
    ranks = ["Bronze", "Silver", "Gold", "Platinum", "Diamond", "Crimson", "Iridescent"]
    allowed = [ranks[:4], ranks[:4], ranks[:5], ranks[:5], ranks[2:5], ranks[4:6], ranks[5:]]
    matrix = dict(zip(ranks, allowed))
    asymmetric = [[a, b] for a in ranks for b in matrix[a] if a not in matrix[b]]
    skill_folds = [31.19, 12.31, 31.04, 11.26, 2.27]
    nested_folds = [20.71, 20.85, 20.66, 21.17, 21.18]
    random = np.array([51.81, 103.97, 156.09, 207.09, 259.65])
    eomm = np.array([51.90, 104.24, 157.50, 209.37, 261.19])
    skill = np.array([52.52, 103.96, 156.05, 207.43, 259.24])
    full = np.array([64.3, 65.1])
    ablated = {"w/o TOE": [62.4, 63.1], "w/o SOE": [63.9, 64.6], "w/o POE": [62.9, 63.8]}
    labels = [
        "honesty",
        "team player",
        "committed gamer",
        "socio-economic status",
        "intelligence",
        "trustworthiness",
        "enacts a gaming role",
        "attractiveness",
        "friendliness",
        "likeability",
        "aggressiveness",
        "humorousness",
    ]
    icc = [
        [0.75, 0.71, 0.95, 0.86, 0.83, 0.75, 0.68, 0.74, 0.80, 0.79, 0.86, 0.38],
        [0.70, 0.70, 0.96, 0.90, 0.84, 0.72, 0.79, 0.71, 0.84, 0.81, 0.84, 0.32],
    ]
    return {
        "108_book_interactions": participant_table(),
        "57_table4": {
            "populations": ["Ranking", "Normal"],
            "full_accuracy": full.tolist(),
            "ablations": ablated,
            "accuracy_loss_percentage_points": {
                name: np.round(full - acc, 1).tolist() for name, acc in ablated.items()
            },
        },
        "66_rank_table_1": {
            "rows": matrix,
            "directional_exceptions": asymmetric,
            "gold_diamond_invitations": sorted(set(matrix["Gold"]) & set(matrix["Diamond"])),
        },
        "179_figure2": {
            "mmr_change": 36,
            "superior_win_percent": 2 * 36,
            "inferior_win_percent": 100 - 2 * 36,
            "rating_difference_from_eq1": 400 * np.log10(50 / 36 - 1),
        },
        "183_table_a3": {
            "skill_folds": skill_folds,
            "nested_folds": nested_folds,
            "skill_mean": np.mean(skill_folds),
            "nested_mean": np.mean(nested_folds),
            "nested_wins_in_five": int(sum(x > y for x, y in zip(nested_folds, skill_folds))),
        },
        "196_table2": {
            "pool_sizes": [100, 200, 300, 400, 500],
            "relative_gain_over_random_percent": (100 * (eomm / random - 1)).tolist(),
            "relative_gain_over_skill_percent": (100 * (eomm / skill - 1)).tolist(),
        },
        "220_implicit_attribute_reliability": {
            "labels": labels,
            "icc_1": icc[0],
            "icc_2": icc[1],
            "lowest_reliability_by_panel": [labels[np.argmin(panel)] for panel in icc],
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2) + "\n", encoding="utf8")
