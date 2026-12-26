# SPDX-License-Identifier: Apache-2.0
"""Asynchronous user reassignment in Wang & Wu (2018), Algorithm 3."""

import numpy as np

from gamematch.matching.preferences import latency_groups


def latency_walk(distances, eligible, *, beta, steps, seed=0):
    """Return the final assignment and the diameter after each individual clock event.

    Every movable user has the same exponential clock rate. With instantaneous
    serialized decisions, the next user's identity is uniform among movable users.
    At wakeup the user samples a different eligible group with weights from Eq. 11.
    """
    if not np.isfinite(beta) or beta < 0 or not isinstance(steps, (int, np.integer)) or steps < 0:
        raise ValueError("expected finite nonnegative beta and a nonnegative number of events")
    labels = latency_groups(distances, eligible, method="minmax")
    mask = np.asarray(eligible)
    i, j = np.triu_indices(len(mask), 1)
    pair_distance = np.asarray(distances)[i, j]
    movable = np.flatnonzero(mask.sum(axis=1) > 1)
    rng = np.random.default_rng(seed)
    path = np.empty(steps + 1)

    def diameter():
        return pair_distance[labels[i] == labels[j]].max(initial=0.0)

    path[0] = diameter()
    if movable.size == 0:
        path.fill(path[0])
        return labels, path
    for t in range(1, steps + 1):
        player = rng.choice(movable)
        targets = np.flatnonzero(mask[player])
        targets = targets[targets != labels[player]]
        costs = np.empty(len(targets))
        for z, target in enumerate(targets):
            labels[player] = target
            costs[z] = diameter()
        weights = np.exp(-beta * (costs - costs.min()))
        selected = rng.choice(len(targets), p=weights / weights.sum())
        labels[player] = targets[selected]
        path[t] = costs[selected]
    return labels, path
