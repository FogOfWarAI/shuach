# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 GameMatch contributors

"""Gensby, Weber and Christiansen's free-for-all decompositions for Glicko-2."""

from itertools import combinations
from math import exp, log, pi, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import expit, ndtr


def _period(state, outcomes, tau):
    """Update a single Glicko-2 period using pre-period opponent states."""
    scale = 173.7178
    rating, rd, volatility = state
    phi = rd / scale
    precision = residual = 0.0
    for (opponent, opponent_rd, _), score in outcomes:
        g = 1 / sqrt(1 + 3 * (opponent_rd / scale / pi) ** 2)
        p = expit(g * (rating - opponent) / scale)
        precision += g * g * p * (1 - p)
        residual += g * (score - p)
    variance = 1 / precision
    delta = residual * variance
    logvar = 2 * log(volatility)
    total = phi * phi + variance

    def objective(x):
        v = exp(x)
        return v * (delta * delta - total - v) / (2 * (total + v) ** 2) - (x - logvar) / tau**2

    if delta * delta > total:
        other = log(delta * delta - total)
    else:
        other = logvar - tau
        while objective(other) < 0:
            other -= tau
    root = brentq(objective, min(other, logvar), max(other, logvar))
    new_volatility = exp(root / 2)
    new_phi = 1 / sqrt(1 / (phi * phi + new_volatility**2) + precision)
    return rating + scale * new_phi**2 * residual, scale * new_phi, new_volatility


class FFAGlicko2:
    """Each completed race supplies a map of player IDs to finish positions.

    Strict uses every pair, casual draws all non-winners, and pairs connects
    consecutive places. Gaps compares each loser only with the winner and
    discounts the rating changes by its share of the total score deficit.
    """

    prior = (1500.0, 350.0, 0.06)

    def __init__(self, method="casual", tau=0.5):
        if method not in {"strict", "casual", "pairs", "gaps"} or not np.isfinite(tau) or tau <= 0:
            raise ValueError("unknown decomposition or invalid volatility constant")
        self.ratings = {}
        self.method, self.tau = method, tau

    def skills(self, players):
        """Return rating means in the requested player order, substituting the prior mean for
        a new player."""
        return [self.ratings.get(p, self.prior)[0] for p in players]

    def win_probabilities(self, players):
        """Probability of the highest independent Gaussian performance (equation 1)."""
        players = tuple(players)
        if len(players) < 2 or len(set(players)) != len(players):
            raise ValueError("expected at least two distinct competitors")
        means, deviations, _ = np.array([self.ratings.get(p, self.prior) for p in players]).T
        probabilities = []
        for i in range(len(players)):
            other = np.arange(len(players)) != i
            gaps = (means[i] - means[other]) / deviations[other]
            scales = deviations[i] / deviations[other]

            def density(z):
                return exp(-0.5 * z * z) * np.prod(ndtr(gaps + scales * z)) / sqrt(2 * pi)

            probabilities.append(quad(density, -10, 10, epsabs=1e-12)[0])
        return np.asarray(probabilities) / sum(probabilities)

    def update(self, placements, time_seconds=None, *, scores=None):
        """Update one free-for-all rating period from player-to-place ranks (smallest first).
        The gaps method also needs scores. The adjacent-pair method requires distinct
        ranks."""
        order = sorted(placements, key=placements.__getitem__)
        ranks = np.asarray([placements[p] for p in order], dtype=float)
        if len(order) < 2 or not np.isfinite(ranks).all() or ranks[1] == ranks[0]:
            raise ValueError("expected finite standings with one winner")
        states = [self.ratings.get(p, self.prior) for p in order]
        n = len(order)
        if self.method == "gaps":
            if scores is None or scores.keys() != placements.keys():
                raise ValueError("gaps requires scores for the full field")
            values = np.asarray([scores[p] for p in order], dtype=float)
            gaps = values[0] - values[1:]
            if not np.isfinite(values).all() or np.min(gaps) < 0 or gaps.sum() <= 0:
                raise ValueError("winner needs the highest score and a positive total deficit")
            ratios = gaps / gaps.sum()
            winner = states[0]
            changes = []
            updated = {}
            for p, loser, ratio in zip(order[1:], states[1:], ratios):
                win = _period(winner, [(loser, 1.0)], self.tau)
                loss = _period(loser, [(winner, 0.0)], self.tau)
                if not changes:
                    winner_uncertainty = win[1:]
                changes.append(ratio * (win[0] - winner[0]))
                updated[p] = (loser[0] + ratio * (loss[0] - loser[0]), *loss[1:])
            # The public simulator retains winner RD and volatility from its first duel.
            updated[order[0]] = (winner[0] + sum(changes), *winner_uncertainty)
        else:
            if self.method == "pairs" and len(set(ranks)) != n:
                raise ValueError("adjacent-pair decomposition needs a strict order")
            edges = (
                zip(range(n - 1), range(1, n))
                if self.method == "pairs"
                else combinations(range(n), 2)
            )
            outcomes = [[] for _ in order]
            for i, j in edges:
                result = 0.5 if ranks[i] == ranks[j] or (self.method == "casual" and i > 0) else 1.0
                outcomes[i].append((states[j], result))
                outcomes[j].append((states[i], 1 - result))
            updated = {
                p: _period(state, results, self.tau)
                for p, state, results in zip(order, states, outcomes)
            }
        self.ratings.update(updated)
