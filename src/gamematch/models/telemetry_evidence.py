# SPDX-License-Identifier: Apache-2.0
"""Evidence regressors for estimating a continuous team-skill proxy from telemetry."""

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVR


def later_record(days, wins, horizon=10):
    """Pair each date's first fixture with the team's next games on later dates.

    The caller supplies a single team's chronological fixtures from one split.
    """
    days, wins = np.asarray(days), np.asarray(wins)
    if (
        days.ndim != 1
        or wins.shape != days.shape
        or horizon <= 0
        or (days[1:] < days[:-1]).any()
        or not np.isin(wins, (0, 1)).all()
    ):
        raise ValueError("expected chronological dates, binary results and a positive horizon")
    unique, first = np.unique(days, return_index=True)
    ends = days.searchsorted(unique, side="right")
    return [
        (i, np.mean(wins[start : start + horizon]))
        for i, start in zip(first, ends)
        if start + horizon <= len(wins)
    ]


def team_evidence_models(seed=0):
    """The six estimator families evaluated by DeepSkill, with Shuach hyperparameters."""
    from catboost import CatBoostRegressor
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor

    return {
        "deep_network": make_pipeline(
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=160, random_state=seed),
        ),
        "xgboost": XGBRegressor(
            n_estimators=100, max_depth=3, learning_rate=0.05, n_jobs=2, random_state=seed
        ),
        "lightgbm": LGBMRegressor(
            n_estimators=100,
            num_leaves=12,
            learning_rate=0.05,
            verbosity=-1,
            random_state=seed,
            n_jobs=2,
        ),
        "catboost": CatBoostRegressor(
            iterations=100,
            depth=4,
            random_seed=seed,
            thread_count=2,
            verbose=False,
            allow_writing_files=False,
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=100, min_samples_leaf=25, random_state=seed, n_jobs=2
        ),
        "linear_svr": make_pipeline(
            StandardScaler(), LinearSVR(C=0.1, dual="auto", max_iter=20000, random_state=seed)
        ),
    }
