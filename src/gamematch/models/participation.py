# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Shuach contributors

"""Forecast next-day appearance among accounts active on the index day."""

from math import log1p
from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_array, check_is_fitted

FEATURE_NAMES = ("log1p_games_today", "active_days_previous_six", "log1p_games_previous_six")


def participation_features(games_today, history_counts):
    """Encode an active account-day and counts on its six preceding calendar days.

    Supply zero for an observed calendar day with no games. An unobserved day
    has unknown activity; callers must define whether to exclude such windows.
    """
    previous = tuple(history_counts)
    counts = (games_today, *previous)
    if len(previous) != 6:
        raise ValueError("supply game counts for six preceding days")
    if any(isinstance(n, bool) or not isinstance(n, Integral) or n < 0 for n in counts):
        raise ValueError("game counts must be nonnegative integers")
    if games_today == 0:
        raise ValueError("the risk set includes accounts active on the index day")
    return log1p(games_today), sum(n > 0 for n in previous), log1p(sum(map(int, previous)))


class NextDayParticipation(ClassifierMixin, BaseEstimator):
    """Standardised L2 logistic baseline for next-day appearance in the same log.

    Each row is produced by participation_features. y records whether the same
    account appears on the next calendar day (0/1). Fit on earlier dates and
    omit index days whose next date is outside observation. predict_proba
    returns columns in classes_ order. coef_ uses one training SD per feature.
    """

    def __init__(self, C=1.0):
        self.C = C

    @staticmethod
    def _matrix(X):
        matrix = check_array(X, dtype=np.float64)
        if matrix.shape[1] != len(FEATURE_NAMES):
            raise ValueError("expected three account-day activity features")
        return matrix

    def fit(self, X, y):
        """Fit the activity-feature classifier to aligned binary next-day appearance labels
        containing both classes. Return self."""
        matrix = self._matrix(X)
        target = np.asarray(y)
        if target.ndim != 1 or not np.array_equal(np.unique(target), [0, 1]):
            raise ValueError("training needs both absent (0) and present (1) account-days")
        pipeline = Pipeline([
            ("scale", StandardScaler()),
            ("logistic", LogisticRegression(C=self.C, solver="lbfgs", max_iter=1000)),
        ])
        pipeline.fit(matrix, target)
        logistic = pipeline.named_steps["logistic"]
        self.pipeline_ = pipeline
        self.classes_ = logistic.classes_
        self.coef_ = logistic.coef_
        self.intercept_ = logistic.intercept_
        self.n_features_in_ = matrix.shape[1]
        return self

    def predict_proba(self, X):
        """Return the probabilities of absence and presence on the next day."""
        check_is_fitted(self, "pipeline_")
        return self.pipeline_.predict_proba(self._matrix(X))

    def predict(self, X):
        """Choose the class with the higher probability for each account-day."""
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]
