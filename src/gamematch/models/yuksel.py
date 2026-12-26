# SPDX-License-Identifier: Apache-2.0
"""Incremental and zero-sum duel ratings from Yuksel (2024), algorithms 1 and 2."""

import math
from dataclasses import dataclass

from scipy.special import expit

Q = math.log(10) / 400


@dataclass(frozen=True)
class _State:
    rating: float = 0.0
    derivative: float = 0.0
    weight: float = 1e-6
    mean: float = 0.0
    variance_sum: float = 0.0

    def discount(self, alpha):
        return 1 / math.sqrt(1 + 3 * (Q * alpha / math.pi)**2 * self.variance_sum / self.weight)

    def advance(self, delta, derivative):
        decay = self.discount(2)
        weight = decay * self.weight + 1
        rating = self.rating + delta
        mean = self.mean + (rating - self.mean) / weight
        variance_sum = decay * self.variance_sum + (rating - self.mean) * (rating - mean)
        return _State(rating, derivative, weight, mean, variance_sum)


class YukselDuel:
    """Elo observation model, alpha=2, maximum update 350, draw score one half."""

    def __init__(self, zero_sum=True):
        self.zero_sum = zero_sum
        self.ratings = {}

    def _states(self, teams):
        if len(teams) != 2 or any(len(team) != 1 for team in teams):
            raise ValueError("expected two singleton teams")
        a, b = teams[0][0], teams[1][0]
        if a == b:
            raise ValueError("players must be distinct")
        return self.ratings.get(a, _State()), self.ratings.get(b, _State())

    def features(self, teams):
        """Return the current left-minus-right duel rating difference scaled to natural log
        odds."""
        a, b = self._states(teams)
        return Q * (a.rating - b.rating)

    def update(self, teams, outcome):
        """Advance both duel rating states from an outcome coded as left loss (0), draw (1)
        or win (2)."""
        if outcome not in (0, 1, 2):
            raise ValueError("expected left loss, draw or win encoded as 0, 1 or 2")
        a, b = self._states(teams)
        p = expit(Q * (a.rating - b.rating))
        error = outcome / 2 - p
        slope = Q * p * (1 - p)
        fa, fb = b.discount(1) * error, -a.discount(1) * error
        da = b.discount(1) * slope + a.discount(2) * a.derivative
        db = a.discount(1) * slope + b.discount(2) * b.derivative
        if self.zero_sum:
            delta = (da * fa - db * fb) / (da**2 + db**2)
            steps = (delta, -delta)
        else:
            steps = (fa / da, fb / db)
        for team, state, force, derivative, step in zip(teams, (a, b), (fa, fb), (da, db), steps):
            delta = max(-350.0, min(350.0, step))
            if delta and (self.zero_sum or delta != step):
                derivative = force / delta
            self.ratings[team[0]] = state.advance(delta, derivative)
