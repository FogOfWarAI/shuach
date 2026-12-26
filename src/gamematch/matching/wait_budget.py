# SPDX-License-Identifier: Apache-2.0
"""A discrete, auditable predict-then-optimize waiting-budget example."""

from numbers import Integral

import numpy as np


def plan_waits(success, waits, budget, *, change_cost=0., dual_iterations=32):
    """Select one timeout per queue cohort under an integer total-wait budget.

    Maximize predicted successes minus change_cost per change of setting.
    Dynamic programming recovers the exact feasible plan. Relaxing the budget
    and solving an unconstrained chain yields a Lagrangian upper bound.
    """
    p, w = np.asarray(success, dtype=float), np.asarray(waits)
    if (p.ndim != 2 or not all(p.shape) or w.shape != (p.shape[1],)
            or not np.issubdtype(w.dtype, np.integer) or (w < 0).any()
            or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any()
            or not isinstance(budget, Integral) or isinstance(budget, bool)
            or budget < len(p)*w.min() or not np.isfinite(change_cost) or change_cost < 0
            or not isinstance(dual_iterations, Integral) or dual_iterations < 1):
        raise ValueError("invalid probabilities, integer timeout options, budget or change penalty")
    budget = min(int(budget), int(len(p) * w.max()))
    d = len(w)
    switch = change_cost * (1-np.eye(d))
    dp = np.full((budget+1, d), -np.inf)
    history = []
    for j, cost in enumerate(w):
        if cost <= budget:
            dp[cost, j] = p[0, j]
    for row in p[1:]:
        following = np.full_like(dp, -np.inf)
        previous = np.zeros_like(dp, dtype=int)
        for j, cost in enumerate(w):
            if cost > budget:
                continue
            transitions = dp[:budget-cost+1] - switch[:, j]
            previous[cost:, j] = transitions.argmax(1)
            following[cost:, j] = transitions.max(1) + row[j]
        history.append(previous)
        dp = following
    spent, j = np.unravel_index(dp.argmax(), dp.shape)
    optimum = float(dp[spent, j])
    path = [j]
    for parents in reversed(history):
        old = parents[spent, j]
        spent -= w[j]
        j = old
        path.append(j)
    path.reverse()

    def dual(price):
        values = p[0] - price*w
        costs = w.copy()
        for row in p[1:]:
            best = (values[:, None]-switch).argmax(0)
            values = values[best]-switch[best, np.arange(d)] + row-price*w
            costs = costs[best]+w
        end = values.argmax()
        return float(values[end]+price*budget), int(costs[end])

    lo, hi = 0., 1.+len(p)*(1.+change_cost)
    bound, _ = dual(lo)
    for _ in range(dual_iterations):
        mid = (lo+hi)/2
        value, cost = dual(mid)
        bound = min(bound, value)
        if cost > budget:
            lo = mid
        else:
            hi = mid
    return {"choice": path, "total_wait": int(w[path].sum()), "objective": optimum,
            "dual_upper_bound": bound}
