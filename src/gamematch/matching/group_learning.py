# SPDX-License-Identifier: Apache-2.0
"""GIMME random search over groups and promoted interaction profiles (Gomes et al.)."""

from numbers import Integral

import numpy as np


def group_learning(histories, group_sizes, *, candidates=100, k=3, weights=(.5, .5), seed=0):
    """Choose groups and three-component profiles by distance-weighted kNN.

    histories maps each player to (profiles, learning_states). Profiles are
    collaboration, competition and self-improvement fractions. The two state
    columns are ability and engagement, both in [0,1]. Each player needs at
    least one recorded task. The caller updates histories after observing a task.
    """
    players = list(histories)
    sizes = tuple(group_sizes)
    weights = np.asarray(weights, dtype=float)
    if (not sizes or any(isinstance(n, bool) or not isinstance(n, Integral) or n <= 0
                         for n in (*sizes, candidates, k)) or sum(sizes) != len(players)
            or weights.shape != (2,) or not np.isfinite(weights).all()
            or np.any(weights < 0) or not np.any(weights)):
        raise ValueError("invalid group sizes, search budget, neighborhood or learning weights")
    rng = np.random.default_rng(seed)
    profiles, states = [], []
    for p in players:
        x, y = (np.asarray(v, dtype=float) for v in histories[p])
        if (x.ndim != 2 or x.shape[1] != 3 or not len(x) or y.shape != (len(x), 2)
                or not np.isfinite(x).all() or not np.isfinite(y).all()
                or not np.allclose(x.sum(1), 1) or np.any(x < 0) or np.any((y < 0) | (y > 1))):
            raise ValueError("invalid player history")
        profiles.append(x)
        states.append(y)
    # Evaluate one candidate per row; group order fixes the meaning of group IDs.
    configurations = np.array([rng.permutation(len(players)) for _ in range(candidates)])
    group_for_slot = np.repeat(np.arange(len(sizes)), sizes)
    membership = np.empty_like(configurations)
    np.put_along_axis(membership, configurations, np.broadcast_to(group_for_slot, membership.shape), axis=1)
    gips = rng.dirichlet(np.ones(3), size=(candidates, len(sizes)))
    predicted = np.empty((candidates, len(players), 2))
    for i, (x, y) in enumerate(zip(profiles, states)):
        distance = np.linalg.norm(gips[np.arange(candidates), membership[:, i], None, :] - x, axis=2)
        idx = np.argsort(distance, axis=1, kind="stable")[:, :k]
        d = np.take_along_axis(distance, idx, 1)
        w = 1 / np.maximum(d, 1e-12)
        exact = d == 0
        w = np.where(exact.any(1, keepdims=True), exact, w)
        predicted[:, i] = (w[:, :, None] * y[idx]).sum(1) / w.sum(1, keepdims=True)
    cls = sum(((membership == g)[:, :, None] * predicted).sum(1) / size
              for g, size in enumerate(sizes)) / len(sizes)
    best = int((cls @ weights).argmax())
    groups = [[players[i] for i in np.flatnonzero(membership[best] == g)] for g in range(len(sizes))]
    return {"groups": groups, "profiles": gips[best], "learning_state": cls[best]}


def mechanic_counts(profile, count):
    """Convert a three-way interaction profile into integer mechanic counts."""
    p = np.asarray(profile, dtype=float)
    if (p.shape != (3,) or not np.isfinite(p).all() or np.any(p < 0)
            or not np.isclose(p.sum(), 1) or isinstance(count, bool)
            or not isinstance(count, Integral) or count < 0):
        raise ValueError("expected a simplex profile and nonnegative integer count")
    quotas = count * p / p.sum()
    result = np.floor(quotas).astype(int)
    extra = count - result.sum()
    result[np.argsort(result - quotas, kind="stable")[:extra]] += 1
    return result
