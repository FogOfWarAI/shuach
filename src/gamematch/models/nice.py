# SPDX-License-Identifier: Apache-2.0
"""Masked nonnegative CP factors for individualized context representations (NICE)."""

import numpy as np
from scipy.optimize import minimize


def choice_factors(appearances, *, rank=6, seed=0):
    """Fit player, context and champion factors to within-context choice proportions.

    Every observed player-context pair supplies a distribution over all training
    champions. Completely unobserved player-context pairs have zero objective weight.
    """
    if rank < 1:
        raise ValueError("positive factor rank required")
    ids = [{}, {}, {}]
    encoded = []
    for row in appearances:
        if len(row) != 3:
            raise ValueError("expected a player, context and champion")
        encoded.append([axis.setdefault(v, len(axis)) for axis, v in zip(ids, row)])
    if not encoded:
        raise ValueError("empty training set")
    obs = np.array(encoded)
    pairs, row = np.unique(obs[:, :2], axis=0, return_inverse=True)
    counts = np.zeros((len(pairs), len(ids[2])))
    np.add.at(counts, (row, obs[:, 2]), 1.0)
    target = counts / counts.sum(axis=1, keepdims=True)
    sizes = np.cumsum([len(axis) * rank for axis in ids])
    rng = np.random.default_rng(seed)

    def unpack(v):
        return [a.reshape(-1, rank) for a in np.split(v, sizes[:-1])]

    def objective(v):
        u, t, f = unpack(v)
        uu, tt = u[pairs[:, 0]], t[pairs[:, 1]]
        product = uu * tt
        err = product @ f.T - target
        derivative = err @ f
        gu, gt = np.zeros_like(u), np.zeros_like(t)
        np.add.at(gu, pairs[:, 0], derivative * tt)
        np.add.at(gt, pairs[:, 1], derivative * uu)
        gradient = np.concatenate((gu.ravel(), gt.ravel(), (err.T @ product).ravel()))
        return 0.5 * np.sum(err**2), gradient

    fit = minimize(
        objective,
        rng.uniform(0.01, 0.15, sizes[-1]),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, None)] * sizes[-1],
        options={"maxiter": 100, "ftol": 1e-6},
    )
    if not np.isfinite(fit.fun) or fit.status not in (0, 1):
        raise RuntimeError(fit.message)
    return [{k: factors[i] for k, i in axis.items()} for axis, factors in zip(ids, unpack(fit.x))]
