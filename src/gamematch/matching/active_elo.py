# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 GameMatch contributors

"""MaxIn-Elo candidate filtering and informative pair selection (Yan et al., 2022)."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


class MaxInElo:
    """Identify the top item by adaptive pairwise comparisons (Algorithm 1).

    Arms are distinct integer indices in range(n). Warm up with uniform pairs,
    fit a ridge-stabilized logistic MLE, then use projected minibatch gradient
    updates and maximal uncertainty in the candidate set. pair() returns None
    once a unique candidate remains. observe() takes a binary or half-point label.
    """

    def __init__(self, n, batch=32, gamma=2.0, alpha=1.0, ridge=0.1, seed=0):
        if (
            not isinstance(n, int)
            or not isinstance(batch, int)
            or n < 2
            or batch < 2
            or min(gamma, alpha, ridge) <= 0
            or not np.isfinite([gamma, alpha, ridge]).all()
        ):
            raise ValueError("invalid number of arms or confidence and step parameters")
        self.n, self.batch, self.gamma, self.alpha, self.ridge = n, batch, gamma, alpha, ridge
        self.rng = np.random.default_rng(seed)
        self.inverse = np.eye(n) / ridge
        self.anchor = self.average = self.current = np.zeros(n)
        self.rows = []
        self.rounds = 0

    def pair(self):
        """Select two distinct item indices for the next comparison, returning None when a
        single candidate remains."""
        if self.rounds < self.batch:
            return tuple(self.rng.choice(self.n, size=2, replace=False))
        diag = self.inverse.diagonal()
        widths = np.sqrt(np.maximum(diag[:, None] + diag[None, :] - 2 * self.inverse, 0))
        ucb = self.average[:, None] - self.average[None, :] + self.gamma * widths
        np.fill_diagonal(ucb, np.inf)
        candidates = np.flatnonzero(ucb.min(axis=1) > 0)
        if len(candidates) == 1:
            return None
        i, j = np.triu_indices(len(candidates), k=1)
        width = widths[candidates[i], candidates[j]]
        chosen = self.rng.choice(np.flatnonzero(np.isclose(width, width.max())))
        return candidates[i[chosen]], candidates[j[chosen]]

    def observe(self, a, b, result):
        """Record a comparison between two different indices from a's perspective (0, 0.5 or
        1), updating the information matrix and batched ratings."""
        if not (0 <= a < self.n and 0 <= b < self.n) or a == b or result not in (0, 0.5, 1):
            raise ValueError("invalid comparison")
        v = self.inverse[:, a] - self.inverse[:, b]
        self.inverse -= np.outer(v, v) / (1 + v[a] - v[b])
        self.rows.append((a, b, result))
        self.rounds += 1
        if len(self.rows) != self.batch:
            return
        a, b, y = map(np.asarray, zip(*self.rows))

        def objective(r):
            difference = r[a] - r[b]
            residual = expit(difference) - y
            grad = np.bincount(a, residual, self.n) - np.bincount(b, residual, self.n)
            return np.sum(np.logaddexp(0, difference) - y * difference), grad

        if self.rounds == self.batch:

            def penalized(r):
                loss, grad = objective(r)
                return loss + 0.5 * self.ridge * (r @ r), grad + self.ridge * r

            fit = minimize(penalized, np.zeros(self.n), jac=True, method="L-BFGS-B")
            if not fit.success:
                raise RuntimeError(fit.message)
            self.anchor = self.current = self.average = fit.x
        else:
            j = self.rounds // self.batch
            proposed = self.current - objective(self.current)[1] / (self.alpha * j)
            delta = proposed - self.anchor
            self.current = self.anchor + delta / max(1.0, np.linalg.norm(delta) / 2)
            self.average = self.average + (self.current - self.average) / j
        self.rows.clear()
