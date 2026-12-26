# SPDX-License-Identifier: Apache-2.0
"""Discrete and particle skill filters from Duffield, Power & Rimella (2024).

The filters retain each competitor's last marginal posterior. Outcome indices are
left loss, draw, left win. A day is the unit of the continuous-time skill clock.
"""

from operator import index

import numpy as np
from scipy.fft import dct, idct
from scipy.special import ndtr


def _likelihood(difference, margin, scale=1.0):
    loss = ndtr((-difference - margin) / scale)
    win = ndtr((difference - margin) / scale)
    return np.stack((loss, np.maximum(1 - loss - win, 0.0), win), axis=-1)


class _DuelFilter:
    def __init__(self, drift, margin):
        if not np.isfinite(drift) or drift < 0 or not np.isfinite(margin) or margin <= 0:
            raise ValueError("expected finite nonnegative drift and positive draw margin")
        self.drift, self.margin = drift, margin
        self.state = {}

    def _elapsed(self, left, right, day):
        if not np.isfinite(day) or left == right:
            raise ValueError("expected a finite time and two distinct players")
        elapsed = [day - self.state[p][0] if p in self.state else 0.0 for p in (left, right)]
        if min(elapsed) < 0:
            raise ValueError("forecast or result predates the player's latest update")
        return elapsed

    def update(self, left, right, day, outcome):
        outcome = index(outcome)
        if outcome not in (0, 1, 2):
            raise ValueError("expected a left loss, draw or win (0/1/2)")
        a, b = self._elapsed(left, right, day)
        x, y = self._posterior(left, right, a, b, outcome)
        self.state[left], self.state[right] = (day, x), (day, y)


class DiscreteSkillFilter(_DuelFilter):
    """Reflecting nearest-neighbor chain with inverse-probit outcome probabilities."""

    def __init__(self, *, bins=33, spacing=0.25, drift=0.03, margin=0.05):
        super().__init__(drift, margin)
        bins = index(bins)
        if bins < 3 or not np.isfinite(spacing) or spacing <= 0:
            raise ValueError("expected at least three ordered states and positive spacing")
        self.spacing = spacing
        self.eigenrates = (1 - np.cos(np.pi * np.arange(bins) / bins)) / spacing**2
        x = np.arange(bins) * spacing
        self.emission = _likelihood(x[:, None] - x[None, :], margin)
        center = np.zeros(bins)
        center[(bins - 1) // 2 : bins // 2 + 1] = 1
        self.prior = self._transition(center / center.sum(), 1.0)

    def _transition(self, p, variance):
        # Cosine eigenvectors diagonalize the generator of the reflecting chain.
        coeff = dct(p, norm="ortho")
        moved = idct(coeff * np.exp(-variance * self.eigenrates), norm="ortho")
        moved = np.maximum(moved, 0.0)
        return moved / moved.sum()

    def _mass(self, player, elapsed):
        if player not in self.state:
            return self.prior
        p = self.state[player][1]
        return self._transition(p, self.drift**2 * elapsed) if elapsed else p

    def probabilities(self, left, right, day):
        """Return left loss, draw and win probabilities at the supplied day by integrating
        over both propagated discrete skill distributions."""
        a, b = self._elapsed(left, right, day)
        return np.einsum("i,ijk,j->k", self._mass(left, a), self.emission, self._mass(right, b))

    def _posterior(self, left, right, a, b, outcome):
        joint = self._mass(left, a)[:, None] * self.emission[:, :, outcome] * self._mass(right, b)
        joint /= joint.sum()
        return joint.sum(axis=1), joint.sum(axis=0)


class ParticleSkillFilter(_DuelFilter):
    """Local bootstrap particle filter with a shared resampling index per match."""

    def __init__(self, *, particles=128, drift=0.03, margin=0.05, seed=0):
        super().__init__(drift, margin)
        self.particles = index(particles)
        if self.particles < 2:
            raise ValueError("expected at least two particles")
        self.rng = np.random.default_rng(seed)

    def probabilities(self, left, right, day):
        """Return left loss, draw and win probabilities at the supplied day by averaging over
        the two players' skill particles."""
        a, b = self._elapsed(left, right, day)
        # Integrate transition and observation noise together for a repeatable
        # forecast. Unknown skill has an independent unit normal prior.
        variance = 1.0 + self.drift**2 * (a + b)
        x = self.state[left][1] if left in self.state else np.zeros(1)
        y = self.state[right][1] if right in self.state else np.zeros(1)
        variance += int(left not in self.state) + int(right not in self.state)
        return _likelihood(x[:, None] - y, self.margin, np.sqrt(variance)).mean(axis=(0, 1))

    def _propagate(self, player, elapsed):
        if player not in self.state:
            return self.rng.standard_normal(self.particles)
        return self.state[player][1] + self.drift * np.sqrt(elapsed) * self.rng.standard_normal(
            self.particles
        )

    def _posterior(self, left, right, a, b, outcome):
        x, y = self._propagate(left, a), self._propagate(right, b)
        weights = _likelihood(x - y, self.margin)[:, outcome]
        if not weights.sum() > 0:
            raise ValueError("observed outcome has zero particle support")
        ix = self.rng.choice(self.particles, size=self.particles, p=weights / weights.sum())
        return x[ix], y[ix]
