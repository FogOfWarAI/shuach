# SPDX-License-Identifier: Apache-2.0
"""Bayesian team ratings with a shared latent player-by-context skill matrix."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.special import log_ndtr, ndtr, ndtri_exp


class ContextFactorRating:
    """Probit adaptation of the FBCS-SRS player/context inner-product model.

    Input design rows give signed roster membership and each match has one context.
    A standard Gaussian prior on each player component shares information across
    contexts. Context priors have mean one along the first axis and zero elsewhere.
    """

    def __init__(self, dimensions=2, sweeps=50, burn_in=25, seed=0):
        if dimensions < 1 or not 0 <= burn_in < sweeps:
            raise ValueError("require positive rank and at least one posterior draw")
        self.dimensions, self.sweeps, self.burn_in, self.seed = dimensions, sweeps, burn_in, seed

    def fit(self, design, contexts, wins):
        """Fit the context-dependent player factors to a signed player design, context IDs
        and binary results. Retain post-burn-in draws and return self."""
        x = sparse.csr_matrix(design, dtype=float)
        wins = np.asarray(wins)
        if (
            wins.shape != (x.shape[0],)
            or len(contexts) != len(wins)
            or not len(wins)
            or not np.isin(wins, (0, 1)).all()
            or not np.isfinite(x.data).all()
        ):
            raise ValueError("expected one context and binary outcome per finite design row")
        self.contexts = {c: i for i, c in enumerate(dict.fromkeys(contexts))}
        idx = np.array([self.contexts[c] for c in contexts])
        self.prior = np.zeros(self.dimensions)
        self.prior[0] = 1.0
        rng = np.random.default_rng(self.seed)
        players = np.zeros((x.shape[1], self.dimensions))
        factors = self.prior + rng.normal(0, 0.1, (len(self.contexts), self.dimensions))
        signs = 2 * wins.astype(float) - 1
        penalty = sparse.eye(x.shape[1], format="csc")
        self.draws = []
        margins = x @ players
        for sweep in range(self.sweeps):
            eta = (margins * factors[idx]).sum(1)
            log_survival = log_ndtr(signs * eta) + np.log1p(-rng.random(len(wins)))
            latent = eta - signs * ndtri_exp(log_survival)
            for d in range(self.dimensions):
                residual = latent - eta + margins[:, d] * factors[idx, d]
                weighted = x.multiply(factors[idx, d, None]).tocsr()
                precision = (weighted.T @ weighted + penalty).tocsc()
                # Perturbation of the normal equations draws the entire player column
                # jointly with covariance precision^{-1}.
                rhs = weighted.T @ (residual + rng.standard_normal(len(wins)))
                rhs += rng.standard_normal(x.shape[1])
                players[:, d] = spsolve(precision, rhs)
                margins[:, d] = x @ players[:, d]
                v = margins[:, d]
                q = 1 + np.bincount(idx, weights=v * v)
                mean = (self.prior[d] + np.bincount(idx, weights=v * residual)) / q
                factors[:, d] = mean + rng.standard_normal(len(q)) / np.sqrt(q)
                eta = latent - residual + v * factors[idx, d]
            if sweep >= self.burn_in:
                self.draws.append((players.copy(), factors.copy()))
        return self

    def probabilities(self, design, contexts):
        """Average predicted win probabilities over fitted draws, integrating the factor
        prior for an unseen context."""
        x = sparse.csr_matrix(design, dtype=float)
        if x.shape != (len(contexts), self.draws[0][0].shape[0]) or not np.isfinite(x.data).all():
            raise ValueError("expected the training player vocabulary and one context per row")
        idx = np.array([self.contexts.get(c, -1) for c in contexts], dtype=int)
        result = np.zeros(len(idx))
        unseen = idx < 0
        for players, factors in self.draws:
            margins = x @ players
            eta = (margins * factors[idx]).sum(1)
            # Integrate a new context's Gaussian prior analytically in the probit link.
            new = margins[unseen]
            eta[unseen] = (new @ self.prior) / np.sqrt(1 + (new * new).sum(1))
            result += ndtr(eta)
        return result / len(self.draws)
