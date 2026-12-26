# SPDX-License-Identifier: Apache-2.0
"""Batch rating methods. Fit completed fixtures only, then forecast from frozen states."""

from collections import defaultdict
from math import log, sqrt

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import lsqr, spsolve
from scipy.special import expit, ndtr


def whole_history(fixtures, *, variance_per_day=14.0, prior=1.0):
    """Return last natural-log-strength per player (Coulom, 2008).

    Fixtures are (day, left ID, right ID, left score in [0,1]). A draw contributes
    half a win and half a loss. The initial prior supplies virtual wins and losses
    versus strength zero. variance_per_day is measured in Elo points squared.
    """
    if not all(np.isfinite(v) and v > 0 for v in (prior, variance_per_day)):
        raise ValueError("prior and variance must be positive and finite")
    index = {}
    dates = defaultdict(set)
    left, right, scores = [], [], []
    for day, a, b, score in fixtures:
        if a == b or not np.isfinite(day) or not 0 <= score <= 1:
            raise ValueError("invalid dated duel")
        for player, side in ((a, left), (b, right)):
            dates[player].add(day)
            side.append(index.setdefault((player, day), len(index)))
        scores.append(score)
    if not scores:
        raise ValueError("at least one training fixture required")

    def incidence(i, j, n):
        rows = np.arange(len(i))
        return coo_matrix((np.tile([1., -1.], len(i)),
                           (rows.repeat(2), np.column_stack((i, j)).ravel())),
                          shape=(len(i), n)).tocsr()

    first, last, earlier, later, precision = [], {}, [], [], []
    natural_variance = variance_per_day * (log(10) / 400)**2
    for player, observed in dates.items():
        days = sorted(observed)
        first.append(index[player, days[0]])
        last[player] = index[player, days[-1]]
        for d0, d1 in zip(days, days[1:]):
            earlier.append(index[player, d0])
            later.append(index[player, d1])
            precision.append(1 / ((d1 - d0) * natural_variance))

    games = incidence(left, right, len(index))
    drift = incidence(earlier, later, len(index))
    penalty = drift.T @ drift.multiply(np.asarray(precision)[:, None])
    strength = np.zeros(len(index))
    for _ in range(100):
        p = expit(games @ strength)
        p0 = expit(strength[first])
        grad = games.T @ (p - scores) + penalty @ strength
        grad[first] += prior * (2 * p0 - 1)
        if np.max(np.abs(grad)) < 1e-7:
            return {player: float(strength[i]) for player, i in last.items()}
        anchor = np.zeros_like(strength)
        anchor[first] = 2 * prior * p0 * (1 - p0)
        hessian = games.T @ games.multiply((p * (1 - p))[:, None]) + penalty + diags(anchor)
        step = spsolve(hessian.tocsc(), grad)
        strength -= step / max(1., np.max(np.abs(step)) / 2.)
    raise RuntimeError("whole-history fit did not converge")


def hypernode_skills(fixtures, *, regularization=1.0, allow_unequal=False):
    """Hard-label H-ZGL with unit player contributions.

    Each fixture contains (left roster, right roster, signed margin). Equal roster
    sizes make the origin arbitrary. Centering at zero reduces problem (6) of
    Ricatte et al. to sparse ridge least squares, with regularization = mu/n.
    With unequal sides the overall mean is identifiable through roster size.
    Pass allow_unequal=True to fit that unpenalized mean. For unseen players use
    the mean of the returned ratings, as specified in Algorithm 1.
    """
    if not np.isfinite(regularization) or regularization <= 0:
        raise ValueError("regularization must be positive")
    index, rows, cols, values, margins = {}, [], [], [], []
    for i, (left, right, margin) in enumerate(fixtures):
        players = (*left, *right)
        if (not len(left) or not len(right) or (not allow_unequal and len(left) != len(right)) or len(set(players)) != len(players)
                or not np.isfinite(margin)):
            raise ValueError("invalid rosters or nonfinite margin")
        for team, sign in ((left, 1.), (right, -1.)):
            for player in team:
                rows.append(i)
                cols.append(index.setdefault(player, len(index)))
                values.append(sign)
        margins.append(margin)
    if not margins:
        raise ValueError("at least one training fixture required")
    design = coo_matrix((values, (rows, cols)), shape=(len(margins), len(index))).tocsr()
    if allow_unequal:
        from scipy.sparse import eye, hstack, vstack

        size_gap = np.asarray(design.sum(axis=1))
        if np.any(size_gap):
            # s = centered skills + common mean. Game labels observe the common
            # mean through team-size differences; only the centered part is shrunk.
            games = hstack([design, size_gap])
            penalty = hstack([sqrt(regularization) * eye(len(index)), np.zeros((len(index), 1))])
            fit = lsqr(
                vstack([games, penalty]),
                np.r_[margins, np.zeros(len(index))],
                atol=1e-10,
                btol=1e-10,
            )
            if fit[1] not in (0, 1, 2, 4, 5):
                raise RuntimeError("H-ZGL fit did not converge")
            return {player: float(fit[0][i] + fit[0][-1]) for player, i in index.items()}
    fit = lsqr(design, margins, damp=sqrt(regularization), atol=1e-10, btol=1e-10)
    if fit[1] not in (0, 1, 2, 4, 5):
        raise RuntimeError("H-ZGL fit did not converge")
    return {player: float(fit[0][i]) for player, i in index.items()}


class ThroughTime:
    """TrueSkill Through Time using Landfried's factor-graph implementation."""

    def fit(self, fixtures):
        """Smooth dated duel results with TrueSkill Through Time and retain each player's
        final posterior and the last training day. Return self."""
        import trueskillthroughtime as ttt

        teams, scores, days = [], [], []
        for day, a, b, score in fixtures:
            if a == b or score not in (0, 0.5, 1) or not np.isfinite(day):
                raise ValueError("invalid dated duel")
            teams.append([[a], [b]])
            scores.append([score, 1 - score])
            days.append(day)
        if not days:
            raise ValueError("at least one training fixture required")
        history = ttt.History(teams, scores, times=days, sigma=1, beta=1, gamma=0.03, p_draw=0.04)
        step, _ = history.convergence(iterations=100, epsilon=1e-5, verbose=False)
        if max(step) > 1e-5:
            raise RuntimeError("TrueSkill Through Time did not converge")
        self.state = {p: curve[-1] for p, curve in history.learning_curves().items()}
        self.cutoff = max(days)
        return self

    def expected_score(self, day, a, b):
        """Forecast a's expected duel score on or after the last training day, with a draw
        counting as half a win."""
        if day < self.cutoff or a == b:
            raise ValueError("forecast future fixtures between distinct players")

        def state(player):
            if player not in self.state:
                return 0., 1.
            last, skill = self.state[player]
            return skill.mu, skill.sigma**2 + (day - last) * 0.03**2

        ma, va = state(a)
        mb, vb = state(b)
        sd = sqrt(va + vb + 2)
        # The library defines its two-side draw margin with beta=1.
        from scipy.special import ndtri

        margin = sqrt(2) * ndtri(0.52)
        return float((ndtr((ma - mb - margin) / sd) + ndtr((ma - mb + margin) / sd)) / 2)
