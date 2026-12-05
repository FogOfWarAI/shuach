"""Run the PlayeRank and Performance Index comparators in PandaSkill Table IV.

Cache each independent (role, fold) in scratch to avoid holding 25 fitted forests
in memory. All preprocessing, models, probability metrics and ratings use the
fixed author revision checked by pandaskill_paper.prepare.
"""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from pandaskill_paper import FEATURES, REVISION, digest, prepare, run_rating


def compare(args):
    from threadpoolctl import threadpool_limits

    data = prepare(args.checkout.resolve(), args.data.resolve(), args.scratch.resolve())
    from pandaskill.experiments.general.utils import ROLES
    from pandaskill.experiments.performance_score import training_testing_cv as cv
    from pandaskill.libs.performance_score.perf_index_model import PerformanceIndexModel
    from pandaskill.libs.performance_score.playerank_model import PlayerankModel

    stagedir = args.scratch.resolve() / (args.method + "-folds-v1")
    stagedir.mkdir(exist_ok=True)
    train, test = cv._compute_game_id_cross_validation(data, 5, 42)

    def one(job):
        fold, role = job
        path = stagedir / f"{fold}-{role}.npz"
        if not path.exists():
            x, y, _ = cv._get_role_cv_training_data(data, FEATURES, train[fold], role)
            if args.method == "playerank":
                model = PlayerankModel(C=0.1, kernel="linear", max_iter=50_000, random_state=42)
            else:
                model = PerformanceIndexModel(n_estimators=500, n_jobs=2, random_state=42)
            model.fit(x, y)
            xt, yt, index = cv._get_role_cv_training_data(data, FEATURES, test[fold], role)
            prob = model.predict_proba(xt)[:, 1]
            scores = model.compute_performance_scores(xt)
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(
                tmp,
                y=yt,
                p=prob,
                score=scores,
                games=index.get_level_values(0),
                players=index.get_level_values(1),
            )
            tmp.replace(path)
        with np.load(path, allow_pickle=False) as cached:
            metrics = cv._evaluate_game_perf_model(cached["p"], cached["y"])
            index = pd.MultiIndex.from_arrays(
                [cached["games"], cached["players"]], names=data.index.names
            )
            return metrics, pd.DataFrame({"performance_score": cached["score"]}, index=index)

    jobs = [(fold, role) for fold in range(5) for role in ROLES]
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(one, jobs))
    scores = pd.concat([frame for _, frame in rows]).sort_index()
    if not scores.index.is_unique or len(scores) != len(data):
        raise ValueError("incomplete out-of-fold predictions")
    scores.to_csv(stagedir / "out-of-fold.csv")
    result = {
        "method": args.method,
        "source_revision": REVISION,
        "seed": 42,
        "folds": 5,
        "roles": list(ROLES),
        "player_games": len(scores),
        "score_file_sha256": digest(stagedir / "out-of-fold.csv"),
        "fold_metrics": [dict(fold=f + 1, role=r, **m) for (f, r), (m, _) in zip(jobs, rows)],
    }
    result["ratings"] = {
        kind: run_rating(data, stagedir, kind, result) for kind in ("ewma", "meta_ffa_openskill")
    }
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=("playerank", "perf_index"))
    for name in ("checkout", "data", "scratch", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    os.environ.setdefault("MPLBACKEND", "Agg")
    compare(p.parse_args())
