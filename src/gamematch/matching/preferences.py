# SPDX-License-Identifier: Apache-2.0
"""Network, attribute, role and preference-based matchmaking components."""

from itertools import combinations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


def latency_groups(distances, eligible, *, method="minmax"):
    """Assign users to eligible game modes, minimizing the worst group diameter.

    distances is a symmetric pairwise latency matrix. Eligible is a Boolean
    user-by-group mask. Groups can have arbitrary size. Users with a single
    choice are placed first. Implements Wang & Wu algorithms 1 and 2 for
    general topologies, plus the exact bottleneck objective (equation 1).
    """
    if method not in ("minmax", "boundary_first", "exact"):
        raise ValueError("unknown latency assignment method")
    d = np.asarray(distances, dtype=float)
    mask = np.asarray(eligible)
    if (mask.ndim != 2 or not all(mask.shape) or mask.dtype != bool
            or not mask.any(axis=1).all() or d.shape != (len(mask), len(mask))
            or not np.isfinite(d).all() or (d < 0).any() or not np.allclose(d, d.T)
            or not np.allclose(np.diag(d), 0)):
        raise ValueError("expected symmetric nonnegative latencies and nonempty eligible groups")
    n, m = mask.shape
    if method == "exact":
        # t >= d[i,j]*(x[i,g]+x[j,g]-1) for each eligible shared group g.
        t = n*m
        row, col, val = [], [], []
        lo, hi = [], []
        for i in range(n):
            for g in np.flatnonzero(mask[i]):
                row.append(i)
                col.append(i*m + g)
                val.append(1.)
            lo.append(1.)
            hi.append(1.)
        for i, j in combinations(range(n), 2):
            for g in np.flatnonzero(mask[i] & mask[j]):
                row.extend([len(lo)]*3)
                col.extend([i*m+g, j*m+g, t])
                val.extend([d[i, j], d[i, j], -1])
                lo.append(-np.inf)
                hi.append(d[i, j])
        a = coo_matrix((val, (row, col)), shape=(len(lo), t+1)).tocsr()
        solution = milp(np.r_[np.zeros(t), 1], integrality=np.r_[np.ones(t), 0],
                        bounds=Bounds(0, np.r_[mask.ravel(), d.max()]),
                        constraints=LinearConstraint(a, lo, hi))
        if not solution.success:
            raise RuntimeError(solution.message)
        return solution.x[:t].reshape(n, m).argmax(1)

    forced = mask.sum(1) == 1
    labels = np.where(forced, mask.argmax(1), -1)
    diameters = np.zeros(m)
    for g in range(m):
        idx = labels == g
        diameters[g] = d[np.ix_(idx, idx)].max(initial=0.)
    for _ in range(n - forced.sum()):
        waiting = np.flatnonzero(labels < 0)
        gains = np.full((len(waiting), m), np.inf)
        for g in range(m):
            eligible_rows = np.flatnonzero(mask[waiting, g])
            idx = waiting[eligible_rows]
            worst = d[np.ix_(idx, labels == g)].max(axis=1, initial=0.)
            gains[eligible_rows, g] = np.maximum(worst - diameters[g], 0.)
        if method == "minmax":
            r, g = np.unravel_index(gains.argmin(), gains.shape)
        else:
            r = np.where(np.isfinite(gains), gains, -np.inf).max(axis=1).argmax()
            g = gains[r].argmin()
        labels[waiting[r]] = g
        diameters[g] += gains[r, g]
    return labels


def nested_round(platform, skill, platforms, vacancies, mean_skills, attribute_fits, weights, *, band):
    """Choose an open, compatible, similar-skill round by weighted attribute fit.

    Each row of attribute_fits contains caller-computed binary matches for age,
    country, level, mode, role and vehicle use (Stroh-Maraun et al., Eq. 2).
    band is the absolute skill tolerance. No qualifying round returns None.
    """
    means = np.asarray(mean_skills, dtype=float)
    free = np.asarray(vacancies)
    fits, w = np.asarray(attribute_fits), np.asarray(weights, dtype=float)
    platforms = np.asarray(platforms)
    if (means.ndim != 1 or fits.shape != (len(means), 6) or platforms.shape != means.shape
            or free.shape != means.shape or not np.issubdtype(free.dtype, np.integer)
            or (free < 0).any() or not np.isfinite(means).all() or not np.isfinite(skill)
            or not np.isfinite(band) or band < 0 or not np.isin(fits, (0, 1)).all()
            or w.shape != (6,) or not np.isfinite(w).all() or (w < 0).any()
            or not np.isclose(w.sum(), 1)):
        raise ValueError("invalid round properties, tolerance or attribute weights")
    options = np.flatnonzero((platforms == platform) & (free > 0) & (np.abs(means-skill) <= band))
    return int(options[(fits[options] @ w).argmax()]) if len(options) else None


def preference_profile(attributes, responses):
    """Per-person Pearson impact scores for rated profiles (Riegelsberger et al.).

    Constant features or responses have undefined correlations and return NaN.
    """
    x, y = np.asarray(attributes, dtype=float), np.asarray(responses, dtype=float)
    if (x.ndim != 2 or len(x) < 2 or not x.shape[1] or y.shape != (len(x),)
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("expected at least two aligned finite profile ratings")
    xc, yc = x - x.mean(0), y - y.mean()
    denom = np.linalg.norm(xc, axis=0) * np.linalg.norm(yc)
    return np.divide(xc.T @ yc, denom, where=denom > 0, out=np.full(x.shape[1], np.nan))


def style_teams(styles, times_played, knows_game, *, team_size=2, role_weight=.8):
    """Escape-room participant ordering using the per-style scales of Table 1.

    Each of four 0–10 DGD1 styles is mixed with a 0–10 experience index.
    The index weights prior knowledge and capped escape-room experience equally.
    Descending adjacent blocks implement the paper's disjoint high-score groups.
    """
    scores = np.asarray(styles, dtype=float)
    counts, known = np.asarray(times_played, dtype=float), np.asarray(knows_game)
    if (scores.ndim != 2 or scores.shape[1] != 4 or not np.isfinite(scores).all()
            or np.any((scores < 0) | (scores > 10)) or counts.shape != (len(scores),)
            or not np.isfinite(counts).all() or (counts < 0).any() or known.shape != counts.shape
            or not np.isin(known, (0, 1)).all() or not 0 <= role_weight <= 1
            or not isinstance(team_size, (int, np.integer)) or isinstance(team_size, bool)
            or team_size < 1 or len(scores) % team_size):
        raise ValueError("invalid DGD1 scores, experience, knowledge, role weight or team size")
    experience = 5*(known + np.minimum(counts, 5)/5)
    total = role_weight*scores.sum(axis=1) + 4*(1-role_weight)*experience
    return total, np.argsort(-total, kind="stable").reshape(-1, team_size)
