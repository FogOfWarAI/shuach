# SPDX-License-Identifier: Apache-2.0
"""Queue release and offline partition policies for scalar player skills."""

from itertools import combinations
from math import isfinite
from numbers import Integral

import numpy as np


def _size(n):
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 1:
        raise ValueError("team size must be a positive integer")


def _release_cost_term(team_size, high_probability, imbalance_cost):
    _size(team_size)
    if not 0 <= high_probability <= 1 or not isfinite(imbalance_cost) or imbalance_cost < 0:
        raise ValueError("invalid probability or imbalance cost")
    parity = 1 - (2 * high_probability - 1)**(2 * team_size)
    return imbalance_cost * parity


def optimal_release(team_size, high_probability, imbalance_cost):
    """The stationary optimal policy of Dynamic Matching with Teams, Theorem 3.3."""
    return "greedy" if _release_cost_term(team_size, high_probability, imbalance_cost) <= 1 else "patient"


def release_equilibria(team_size, q_greedy, q_patient, imbalance_cost):
    """Return every pure policy equilibrium with policy-dependent arrival rates (Wu §3).

    At a threshold tie both policies can be optimal. If either type has zero
    probability under patient play, patient and greedy make identical matches
    in that market. An empty tuple means neither policy is a best response
    to the market it induces.
    """
    greedy = _release_cost_term(team_size, q_greedy, imbalance_cost) <= 1
    patient = _release_cost_term(team_size, q_patient, imbalance_cost) >= 1 or q_patient in (0, 1)
    return tuple(name for name, valid in (("greedy", greedy), ("patient", patient)) if valid)


def release_teams(high_types, team_size, policy):
    """Simulate one binary skill arrival per period. IDs are arrival indices.

    Return release times and rosters, unserved IDs and total wait by the final
    arrival (including censored entrants). Ties keep the oldest of each type.
    """
    _size(team_size)
    if policy not in ("patient", "greedy"):
        raise ValueError("unknown team release policy")
    queues = ([], [])
    matches, waiting, imbalance, last = [], 0, 0, -1
    for t, kind in enumerate(high_types):
        if kind not in (0, 1):
            raise ValueError("skill types must be binary")
        last = t
        low, high = queues
        waiting += len(low) + len(high)
        queues[int(kind)].append(t)
        queued = len(high) + len(low)
        if queued < 2*team_size:
            continue
        if policy == "patient" and queued == 2*team_size and len(high) % 2:
            continue
        n_high = len(high) - (len(high) % 2 if queued > 2*team_size else 0)
        n_low = 2*team_size - n_high
        roster = high[:n_high] + low[:n_low]
        matches.append((t, tuple(roster[::2]), tuple(roster[1::2])))
        imbalance += n_high % 2
        del high[:n_high]
        del low[:n_low]
    return {"matches": matches, "unserved": sorted(queues[0] + queues[1]),
            "total_wait": waiting, "imbalanced_games": imbalance, "periods": last+1}


def interval_partition(skills, team_size, *, p=1.):
    """Section 7 offline partition from Theoretical Foundations of Team Matchmaking.

    Sort by nonnegative skill, then minimize the p-norm team difference in each
    contiguous block of 2k players. Return pairs of tuples of original row indices.
    """
    _size(team_size)
    skills = np.asarray(skills, dtype=float)
    if (skills.ndim != 1 or not np.isfinite(skills).all() or (skills < 0).any()
            or not p >= 1 or len(skills) % (team_size*2)):
        raise ValueError("invalid skills, exponent, or incomplete pool")
    matches = []
    order = np.argsort(skills, kind="stable")
    for start in range(0, len(skills), 2*team_size):
        block = order[start:start+2*team_size]
        best_gap, best = float("inf"), None
        for rest in combinations(block[1:], team_size-1):
            left = (block[0], *rest)
            right = tuple(i for i in block if i not in left)
            gap = abs(np.linalg.norm(skills[list(left)], ord=p)
                      - np.linalg.norm(skills[list(right)], ord=p))
            if gap < best_gap:
                best_gap, best = gap, (left, right)
        matches.append(best)
    return matches


def order_align(left, right):
    """Maximize strict left wins between two fixed ordered-strength squads.

    OrderAlign (Animesh, 2025) scans opponents by increasing strength. Pair
    each with the weakest remaining winner and use the skipped players for
    unmatched opponents. The returned array maps original right to left indices.
    """
    a, b = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if a.ndim != 1 or b.shape != a.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("expected two equally sized finite skill vectors")
    ordered_a, ordered_b = np.argsort(a, kind="stable"), np.argsort(b, kind="stable")
    sacrificed = []
    result = np.empty(len(a), dtype=int)
    j = 0
    for player in ordered_a:
        if a[player] > b[ordered_b[j]]:
            result[ordered_b[j]] = player
            j += 1
        else:
            sacrificed.append(player)
    result[ordered_b[j:]] = sacrificed
    return result
