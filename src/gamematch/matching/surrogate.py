# SPDX-License-Identifier: Apache-2.0
"""Slot and team assignment under the linear MGMatch surrogate objective."""

from numbers import Integral

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp
from scipy.sparse import eye, kron, vstack


def recover_teams(probabilities, capacities, *, allowed=None, constraints=()):
    """Maximize sum(P[i,j] X[i,j]) for an N-player, D-team pool.

    Each selected player joins one team. Capacities are exact, and excess players
    may wait. Optional scipy LinearConstraint objects index row-major binary X.
    Returns an integer team index per player, with -1 denoting an unused player.
    """
    p = np.asarray(probabilities, dtype=float)
    caps = tuple(capacities)
    if (p.ndim != 2 or not all(p.shape) or p.shape[1] != len(caps)
            or any(isinstance(k, bool) or not isinstance(k, Integral) or k < 1 for k in caps)
            or not np.isfinite(p).all() or np.any((p < 0) | (p > 1))):
        raise ValueError("expected finite assignment probabilities and positive team capacities")
    n, d = p.shape
    permitted = np.ones_like(p, dtype=bool) if allowed is None else np.asarray(allowed)
    if permitted.shape != p.shape or permitted.dtype != bool:
        raise ValueError("allowed must be a boolean mask matching probabilities")
    rows = kron(eye(n), np.ones((1, d)))
    cols = kron(np.ones((1, n)), eye(d))
    shape_constraint = LinearConstraint(vstack((rows, cols), format="csr"),
                                        [0] * n + list(caps), [1] * n + list(caps))
    result = milp(-p.ravel(), integrality=np.ones(p.size), bounds=Bounds(0, permitted.ravel()),
                  constraints=[shape_constraint, *constraints])
    if result.status == 2:
        raise ValueError("no feasible allocation")
    if not result.success:
        raise RuntimeError(result.message)
    x = result.x.reshape(p.shape) > .5
    return np.where(x.any(axis=1), x.argmax(axis=1), -1)


def assign_roles(utilities, allowed=None):
    """Maximize player-slot utility for a fixed team with one player per slot."""
    value = np.asarray(utilities, dtype=float)
    if (value.ndim != 2 or value.shape[0] != value.shape[1] or not value.size
            or not np.isfinite(value).all()):
        raise ValueError("expected a finite square player-by-role utility matrix")
    allowed = np.ones_like(value, dtype=bool) if allowed is None else np.asarray(allowed)
    if allowed.shape != value.shape or allowed.dtype != bool:
        raise ValueError("allowed must be a boolean mask matching utilities")
    _, slots = linear_sum_assignment(np.where(allowed, -value, np.inf))
    return slots


def teams_by_roles(preferences, allowed):
    """Partition a pool into complete role lineups, maximizing declared utilities.

    A player can declare multiple acceptable roles. Each team needs one of each
    role. Rows are players and columns are roles. Returns (team, role) per row.
    """
    values, mask = np.asarray(preferences), np.asarray(allowed)
    if values.ndim != 2 or not all(values.shape) or mask.shape != values.shape:
        raise ValueError("expected aligned player-by-role matrices")
    n, roles = values.shape
    if n % roles:
        raise ValueError("pool does not fill whole teams")
    slots = assign_roles(np.tile(values, (1, n//roles)), np.tile(mask, (1, n//roles)))
    return np.column_stack(np.divmod(slots, roles))
