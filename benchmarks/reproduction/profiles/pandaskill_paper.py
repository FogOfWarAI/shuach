"""Run the released PandaSkill five-fold PScore and rolling rating experiments."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REVISION = "41dc6423d95fdfc9e7f927018e7fbcf189555b5e"
FEATURES = (
    "gold_per_minute cs_per_minute xp_per_minute damage_dealt_per_total_kills "
    "damage_dealt_per_total_kills_per_gold damage_taken_per_total_kills "
    "damage_taken_per_total_kills_per_gold kla largest_multi_kill "
    "largest_killing_spree_per_total_kills wards_placed_per_minute objective_contest_loserate "
    "objective_contest_winrate free_kill_ratio worthless_death_ratio"
).split()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(checkout, data, scratch):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(checkout), *args], text=True).strip()

    if git("rev-parse", "HEAD") != REVISION or git("diff", "HEAD", "--", ":(glob)**/*.py"):
        raise ValueError("expected unchanged Python sources at the documented author revision")
    files = [
        "raw/game_metadata.csv",
        "raw/game_players_stats.csv",
        "preprocessing/game_features.csv",
    ]
    files += [
        f"survey/{kind}/{area}_survey_{kind}.csv"
        for kind in ("answers", "questions")
        for area in ("global", "china", "korea", "north_america", "europe")
    ]
    for name in files:
        pointer = git("show", f"HEAD:pandaskill/artifacts/data/{name}")
        expected = next(
            line.split(":")[1] for line in pointer.splitlines() if line.startswith("oid ")
        )
        if digest(data / name) != expected:
            raise ValueError(f"incorrect released input {name}")
    sys.path.insert(0, str(checkout))
    from pandaskill.experiments.general import utils

    # Author utilities expect ARTIFACTS_DIR/data. Provide links/copies only in scratch.
    for name in files:
        dest = scratch / "data" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            if digest(dest) != digest(data / name):
                raise ValueError(f"stale local input {name}")
        else:
            import shutil

            shutil.copyfile(data / name, dest)
    utils.ARTIFACTS_DIR = str(scratch)
    return utils.load_data(load_features=True, drop_na=True)


def run_pscore(data, scratch):
    from pandaskill.experiments.performance_score.training_testing_cv import (
        compute_performance_scores_cv_loop,
    )
    from pandaskill.libs.performance_score.pscore_model import PScoreModel

    scores, report = compute_performance_scores_cv_loop(
        data,
        FEATURES,
        PScoreModel,
        {
            "n_estimators": 2000,
            "learning_rate": 0.01,
            "n_jobs": 4,
            "monotone_constraints": [1] * 11 + [-1, 1, 1, -1],
        },
        {"n_splits": 5, "random_state": 42, "one_model_per_role": True},
        str(scratch),
        {"specific_games_analysis": [], "visualize_shap_values_distributions": False},
    )
    path = scratch / "out-of-fold.csv"
    scores.to_csv(path)
    return {
        "papers": [39],
        "source_revision": REVISION,
        "score_file_sha256": digest(path),
        "games": data.index.get_level_values("game_id").nunique(),
        "player_games": len(data),
        "performance": report["metrics"],
        "packages": {
            k: version(k) for k in ("pandas", "scikit-learn", "numpy", "xgboost", "openskill")
        },
    }


def run_rating(data, scratch, kind, report):
    from pandaskill.experiments.skill_rating import evaluation, ranking
    from pandaskill.libs.skill_rating.bayesian import compute_bayesian_ratings
    from pandaskill.libs.skill_rating.ewma import compute_ewma_ratings

    path = scratch / "out-of-fold.csv"
    if digest(path) != report["score_file_sha256"]:
        raise ValueError("PScore cache differs from the completed five-fold run")
    scored = data.join(pd.read_csv(path, index_col=[0, 1]), validate="one_to_one").dropna()
    dest = scratch / kind
    dest.mkdir(exist_ok=True)
    if kind == "ewma":
        ratings = compute_ewma_ratings(scored, alpha=0.05)
    else:
        ratings = compute_bayesian_ratings(
            scored,
            "ffa" in kind,
            "meta" in kind,
            "trueskill" if "trueskill" in kind else "openskill",
        )
    rated = scored.join(ratings, validate="one_to_one")
    evaluation.evaluate_skill_ratings(
        rated,
        str(dest),
        {"start_warmup_date": "2019-09-15", "end_warmup_date": "2020-09-15", "C": 1.0},
    )
    table = ranking.create_rankings(
        rated, str(dest), {"min_nb_games": 10, "since": "2024-03-15", "date": "2024-09-15"}
    )
    ranking.evaluate_ranking(table, str(dest))
    return rating_summary(dest)


def rating_summary(dest):
    summary = yaml.safe_load((dest / "skill_ratings_metrics.yaml").read_text())
    experts = yaml.safe_load((dest / "ranking_experts_evaluation.yaml").read_text())
    # Publish aggregate metrics only. Individual answers and ratings remain in scratch.
    return {
        "accuracy": summary["accuracy"],
        "ece": summary["ece"],
        "rolling_months": len(summary["coefs_rolling_window"]),
        "region_scores": {
            group: {key: summary[group][key] for key in ("accuracy", "ece")}
            for group in ("interregion_metrics", "intra_region_metrics")
        },
        "expert_majorities": {
            area: {
                "concordance": v["majority_concordance"],
                "experts": v["nb_experts"],
                "players": v["nb_unique_players"],
            }
            for area, v in experts.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "data", "scratch", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "stage",
        choices=(
            "pscore",
            "openskill",
            "ffa_openskill",
            "meta_openskill",
            "meta_ffa_openskill",
            "meta_ffa_trueskill",
            "ewma",
        ),
    )
    args = parser.parse_args()
    os.environ.setdefault("MPLBACKEND", "Agg")
    dataset = prepare(args.checkout.resolve(), args.data.resolve(), args.scratch.resolve())
    if args.stage == "pscore":
        result = run_pscore(dataset, args.scratch)
    else:
        result = json.loads(args.output.read_text(encoding="utf-8"))
        result.setdefault("ratings", {})[args.stage] = run_rating(
            dataset, args.scratch, args.stage, result
        )

    def numeric(value):
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"Unexpected result type {type(value).__name__}")

    args.output.write_text(
        json.dumps(result, indent=2, default=numeric, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
