# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 GameMatch contributors

"""Single-feature, equal-weight and learned hybrid behavioral ratings (Dehpanah et al.)."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


class BehavioralRating:
    """Train a hybrid rating on pre-match player profiles and binary team outcomes.

    Each training row contains one player's cumulative features through earlier
    matches and the later team outcome. Missing history may be encoded as NaN
    and is assigned the training population mean. Predict teams by their
    highest-rated member as in the competitive-shooter study.
    """

    def fit(self, features, outcomes):
        """Fit the feature scaler and normalized logistic weights on training feature rows
        and binary outcomes. Return self."""
        x = np.asarray(features, dtype=float)
        if x.ndim != 2 or not np.isfinite(x).any(axis=0).all() or np.isinf(x).any():
            raise ValueError("each feature needs a finite training observation")
        self.scaler = StandardScaler().fit(x)
        z = np.nan_to_num(self.scaler.transform(x))
        regression = LogisticRegression(C=1).fit(z, outcomes)
        if len(regression.classes_) != 2 or set(regression.classes_) != {0, 1}:
            raise ValueError("expected binary win labels")
        weights = regression.coef_[0]
        self.weights = weights / max(np.sum(np.abs(weights)), np.finfo(float).tiny)
        return self

    def scores(self, features, *, method="weighted"):
        """Return one score per row from fitted standardized features, using learned weights,
        a sum or a single column index."""
        z = self.scaler.transform(np.asarray(features, dtype=float))
        z = np.nan_to_num(z)
        if method == "weighted":
            return z @ self.weights
        if method == "sum":
            return z.sum(axis=1)
        if isinstance(method, int) and 0 <= method < z.shape[1]:
            return z[:, method]
        raise ValueError("expected weighted, sum, or a feature column index")
