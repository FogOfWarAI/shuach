"""Recompute the Rummy paper's two worked calibration constraints."""

import argparse
import json
from pathlib import Path

from gamematch.models.hand_scores import HandScoreRating


def evaluate():
    model = HandScoreRating(beta=-0.012690)
    model.ratings = {"strong": 1500.0, "weak": 1000.0}
    share = model.benchmark_share("strong", "weak", 40, 40)
    before = model.ratings.copy()
    model.update("strong", "weak", 40, 40, 2, 80)
    return {
        "initial_rating": 1000,
        "max_hand_points": 80,
        "maximum_rating_change": 80 * model.k,
        "published_maximum_rating_change": 50,
        "alpha": model.alpha,
        "beta_tuned_in_paper": model.beta,
        "equal_hand_rating_gap": 500,
        "predicted_score_ratio": share / (1 - share),
        "paper_ratio": 2 / 80,
        "changes_when_observation_equals_benchmark": {
            p: model.ratings[p] - before[p] for p in before
        },
        "observation": "The paper requires a positive hand coefficient in its sign discussion but reports a negative selected beta.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(json.dumps(evaluate(), indent=2) + "\n", encoding="utf-8")
