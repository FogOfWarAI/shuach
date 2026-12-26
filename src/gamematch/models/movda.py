# SPDX-License-Identifier: Apache-2.0
"""Margin of Victory Differential Analysis (MOVDA, Algorithm 1)."""

import math

import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit


class MOVDA:
    """Fit an expected signed margin curve, then update two competitor ratings."""

    def __init__(self, *, k=32., weight=1., scale=400.):
        if not np.isfinite([k, weight, scale]).all() or k <= 0 or weight < 0 or scale <= 0:
            raise ValueError("invalid update parameters")
        self.k, self.weight, self.scale = k, weight, scale
        self.ratings = {}

    def fit_margin(self, differences, home, margins):
        """Estimate the rating-gap and home effects from aligned historical differences, home
        indicators and signed margins. Return self."""
        diff, home, y = [np.asarray(v, dtype=float) for v in (differences, home, margins)]
        if (diff.ndim != 1 or diff.shape != home.shape or diff.shape != y.shape
                or len(y) < 4 or not np.isfinite([diff, home, y]).all()):
            raise ValueError("expected aligned finite training examples")

        def residual(theta):
            alpha, beta, gamma, delta = theta
            return alpha*np.tanh(beta*diff) + gamma + delta*home - y

        fit = least_squares(residual, [max(1., y.std()), 1/self.scale, 0., 0.],
                            bounds=([0, 0, -np.inf, -np.inf], np.inf), max_nfev=10000)
        if not fit.success:
            raise RuntimeError(fit.message)
        self.parameters = fit.x
        return self

    def difference(self, left, right):
        """Return the current left-minus-right rating for distinct contestants, using zero
        for unseen IDs."""
        if left == right:
            raise ValueError("expected distinct contestants")
        return self.ratings.get(left, 0.) - self.ratings.get(right, 0.)

    def probability(self, left, right):
        """Return the logistic left-side win estimate from the current rating difference and
        configured scale."""
        return expit(math.log(10) * self.difference(left, right) / self.scale)

    def update(self, left, right, score, margin, home=0.):
        """Update both contestant ratings from the left outcome (0, 0.5 or 1), signed margin
        and optional home indicator."""
        if score not in (0, .5, 1) or not np.isfinite([margin, home]).all():
            raise ValueError("invalid score, margin or home indicator")
        diff = self.difference(left, right)
        change = self.k * (score - self.probability(left, right))
        if self.weight:
            alpha, beta, gamma, delta = self.parameters
            change += self.weight * (margin - alpha*np.tanh(beta*diff) - gamma - delta*home)
        self.ratings[left] = self.ratings.get(left, 0.) + change
        self.ratings[right] = self.ratings.get(right, 0.) - change
