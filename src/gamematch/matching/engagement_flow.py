# SPDX-License-Identifier: Apache-2.0
"""Finite-horizon fluid matching with skill levels and losing-streak churn."""

from itertools import combinations_with_replacement
from numbers import Integral

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import block_diag


def optimize_streak_matching(arrivals, win_probabilities, *, loss_limit=2, same_skill=False):
    """Maximize player appearances over time in Chen et al.'s losing-streak setting.

    arrivals[t,s] supplies new players of skill s with zero losses. All active
    mass plays one game per period. A win resets a streak. A loss at loss_limit
    exits the population. Returns fractional matches per unordered state pair,
    their states (skill, consecutive losses), and active mass per period. The
    finite planning horizon is explicit and there are no terminal rewards.
    """
    a, p = np.asarray(arrivals, dtype=float), np.asarray(win_probabilities, dtype=float)
    if (a.ndim != 2 or not all(a.shape) or not np.isfinite(a).all() or (a < 0).any()
            or p.shape != (a.shape[1], a.shape[1]) or not np.isfinite(p).all()
            or (p < 0).any() or (p > 1).any() or not np.allclose(p+p.T, 1)
            or isinstance(loss_limit, bool) or not isinstance(loss_limit, Integral) or loss_limit < 1):
        raise ValueError("invalid type arrivals, pair probabilities or losing-streak length")
    t, types = a.shape
    states = [(s, run) for s in range(types) for run in range(loss_limit)]
    pairs = [(i, j) for i, j in combinations_with_replacement(range(len(states)), 2)
             if not same_skill or states[i][0] == states[j][0]]
    used = np.zeros((len(states), len(pairs)))
    returned = np.zeros_like(used)
    for col, (i, j) in enumerate(pairs):
        for me, opp in ((i, j), (j, i)):
            s, run = states[me]
            chance = p[s, states[opp][0]]
            used[me, col] += 1
            returned[s*loss_limit, col] += chance
            if run+1 < loss_limit:
                returned[me+1, col] += 1-chance
    equations = block_diag([used]*t, format="lil")
    for day in range(1, t):
        block = slice(day*len(states), (day+1)*len(states))
        prev = slice((day-1)*len(pairs), day*len(pairs))
        equations[block, prev] = -returned
    entrants = np.zeros((t, len(states)))
    entrants[:, ::loss_limit] = a
    lp = linprog(-np.ones(len(pairs)*t), A_eq=equations.tocsr(), b_eq=entrants.ravel(),
                 bounds=(0, None), method="highs")
    if not lp.success:
        raise RuntimeError(lp.message)
    matches = lp.x.reshape(t, -1)
    return {"states": states, "pairs": pairs, "matches": matches,
            "active_mass": 2 * matches.sum(axis=1)}
