"""Recompute Table I and the held-out mid-lane SHAP explanation."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from pandaskill_paper import FEATURES, REVISION, digest, prepare

# Table I lists PScore, post-game rating and update in that order.
PUBLISHED = {
    ("Hanwha Life Esports", "Bot"): (82.52, 92.68, 0.50),
    ("T1", "Mid"): (81.02, 84.43, 0.45),
    ("T1", "Bot"): (74.20, 88.93, 0.29),
    ("Hanwha Life Esports", "Jungle"): (69.88, 91.84, 0.20),
    ("Hanwha Life Esports", "Mid"): (59.09, 89.61, 0.17),
    ("T1", "Support"): (58.76, 90.26, 0.05),
    ("Hanwha Life Esports", "Support"): (52.95, 90.84, -0.11),
    ("T1", "Jungle"): (43.11, 89.15, -0.20),
    ("Hanwha Life Esports", "Top"): (31.97, 86.10, -0.30),
    ("T1", "Top"): (28.29, 86.73, -0.81),
}


def run(args):
    dataset = prepare(args.checkout.resolve(), args.data.resolve(), args.scratch.resolve())
    from pandaskill.experiments.performance_score import training_testing_cv as cv
    from pandaskill.libs.performance_score.pscore_model import PScoreModel
    from pandaskill.libs.skill_rating.bayesian import compute_bayesian_ratings

    path = args.scratch / "out-of-fold.csv"
    if digest(path) != json.loads(args.pscore.read_text())["score_file_sha256"]:
        raise ValueError("PScore file differs from the five-fold run")
    scored = dataset.join(pd.read_csv(path, index_col=[0, 1]), validate="one_to_one").dropna()
    game = 36348
    ratings = compute_bayesian_ratings(scored, True, True, "openskill").xs(game)
    case = scored.xs(game).join(ratings, validate="one_to_one")
    case["update"] = case["skill_rating_after"] - case["skill_rating_before"]
    case = case.set_index(["team_name", "role"])
    expected = pd.DataFrame.from_dict(PUBLISHED, orient="index").to_numpy()
    values = case.loc[list(PUBLISHED), ["performance_score", "skill_rating_after", "update"]]
    errors = np.abs(values.to_numpy() - expected)

    train, test = cv._compute_game_id_cross_validation(dataset, 5, 42)
    fold = next(i for i, ids in enumerate(test) if game in ids)
    x, y, _ = cv._get_role_cv_training_data(dataset, FEATURES, train[fold], "Mid")
    model = PScoreModel(
        n_estimators=2000,
        learning_rate=0.01,
        n_jobs=4,
        monotone_constraints=[1] * 11 + [-1, 1, 1, -1],
    )
    model.fit(x, y)
    target = case.loc[[("T1", "Mid")], FEATURES].to_numpy()
    explanation = shap.Explainer(model.model)(model.scaler.transform(target))
    effects = explanation.values[0]
    top = int(np.argmax(np.abs(effects)))
    margin = (explanation.base_values + effects.sum()).item()
    return {
        "source_revision": REVISION,
        "paper_table": "I",
        "game": game,
        "held_out_fold": fold + 1,
        "table_summary": {
            k: {
                "players": len(values),
                "mean_absolute_difference": float(errors[:, i].mean()),
                "maximum_absolute_difference": float(errors[:, i].max()),
            }
            for i, k in enumerate(values.columns)
        },
        "shap_figure": {
            "features": len(effects),
            "largest_absolute_feature": FEATURES[top],
            "largest_feature_contribution": float(effects[top]),
            "paper_top_feature": "kla",
            "paper_top_contribution": 3.21,
            "reconstructed_log_odds": margin,
            "paper_log_odds": 4.432,
            "absolute_probability_reconstruction_error": float(
                abs(1 / (1 + np.exp(-margin)) - model.predict_proba(target)[0, 1])
            ),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "data", "scratch", "pscore", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
