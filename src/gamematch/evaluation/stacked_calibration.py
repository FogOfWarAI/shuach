# SPDX-License-Identifier: Apache-2.0
"""Held-out value calibration for off-policy direct estimates (Laufer et al., 2013)."""

import numpy as np


class StackedCalibration:
    """Calibrate held-out policy-value predictions against observed rewards using a linear
    fit or Gaussian radial-basis corrections."""
    def __init__(self, method="rbf", *, centers=100, sigma=1.0, seed=0):
        if method not in ("linear", "rbf") or centers < 1 or not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("invalid calibration configuration")
        self.method, self.n, self.sigma, self.seed = method, centers, sigma, seed

    def _design(self, x):
        if self.method == "linear":
            return np.column_stack((np.ones(len(x)), x))
        return np.column_stack(
            (np.ones(len(x)), np.exp(-(((x[:, None] - self.centers) / self.sigma) ** 2)))
        )

    def fit(self, scores, rewards):
        """scores must be out-of-training predictions of the frozen policy value model."""
        x, y = np.asarray(scores, dtype=float), np.asarray(rewards, dtype=float)
        if x.ndim != 1 or x.shape != y.shape or not len(x) or not np.isfinite([x, y]).all():
            raise ValueError("expected paired finite validation scores and rewards")
        self.centers = np.random.default_rng(self.seed).choice(
            x, min(self.n, len(x)), replace=False
        )
        target = y if self.method == "linear" else y - x
        self.coef = np.linalg.lstsq(self._design(x), target, rcond=1e-8)[0]
        return self

    def predict(self, scores):
        """Apply the fitted calibration coefficients to numeric scores and return estimates
        with the same shape as the input."""
        x = np.asarray(scores, dtype=float)
        pred = self._design(x.ravel()) @ self.coef
        if self.method == "rbf":
            pred += x.ravel()
        return pred.reshape(x.shape)
