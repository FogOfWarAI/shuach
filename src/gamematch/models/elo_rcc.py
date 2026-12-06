# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 GameMatch contributors

"""Online residual counter categories for recurring players or strategies (Lin and Wu)."""

from math import log
from numbers import Integral

import numpy as np
from scipy.special import expit, softmax


class EloRCC:
    """Learn Elo strength and a skew-symmetric residual matchup table online.

    Uses the author's post-Elo-update residual and softmax-gradient refinement.
    probability takes two entity IDs. update takes left win/draw/loss as 1, 0.5
    or 0. The sampling RNG and model state are per-instance.
    """

    def __init__(self, categories=3, k=0.1, residual_rate=0.00025, category_rate=0.01, seed=0):
        if not isinstance(categories, Integral) or isinstance(categories, bool) or categories < 1:
            raise ValueError("categories must be a positive integer")
        if not (
            0 < residual_rate <= 1
            and np.isfinite(k)
            and k > 0
            and np.isfinite(category_rate)
            and category_rate > 0
        ):
            raise ValueError("invalid learning rates")
        self.k, self.residual_rate, self.category_rate = k, residual_rate, category_rate
        self.ratings = {}
        self.logits = {}
        self.residuals = {}
        self.table = np.zeros((categories, categories))
        self._zero = np.zeros(categories)
        self._rng = np.random.default_rng(seed)

    def _elo(self, a, b):
        return expit((self.ratings.get(a, 1000.0) - self.ratings.get(b, 1000.0)) * log(10) / 400)

    def probability(self, a, b):
        """Return a's clipped expected score against b from the Elo baseline and the two
        inferred categories' residual."""
        i = self.logits.get(a, self._zero).argmax()
        j = self.logits.get(b, self._zero).argmax()
        return float(np.clip(self._elo(a, b) + self.table[i, j], 0, 1))

    def update(self, a, b, score):
        """Apply a's observed score (0, 0.5 or 1) to the Elo and counter-category estimates
        in place."""
        if score not in (0.0, 0.5, 1.0):
            raise ValueError("score must be a loss, draw or win")
        if a == b:
            # Identical strategies convey no orientation or relative strength.
            return
        delta = self.k * (score - self._elo(a, b))
        self.ratings[a] = self.ratings.get(a, 1000.0) + delta
        self.ratings[b] = self.ratings.get(b, 1000.0) - delta
        target = score - self._elo(a, b)
        pa, pb = (softmax(self.logits.get(p, self._zero)) for p in (a, b))
        i, j = (self._rng.choice(len(prob), p=prob) for prob in (pa, pb))
        if i != j:
            self.table[i, j] += self.residual_rate * (target - self.table[i, j])
            self.table[j, i] = -self.table[i, j]
        for player, opponent, residual, prob in ((a, j, target, pa), (b, i, -target, pb)):
            if player not in self.residuals:
                self.residuals[player] = self._zero.copy()
                self.logits[player] = self._zero.copy()
            expected = self.residuals[player]
            expected[opponent] += self.residual_rate * (residual - expected[opponent])
            closest = np.abs(self.table - expected).sum(axis=1).argmin()
            self.logits[player] -= self.category_rate * prob
            self.logits[player][closest] += self.category_rate
