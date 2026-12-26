# SPDX-License-Identifier: Apache-2.0
"""Exact small-instance reference for cloud session formation and server rental."""

from dataclasses import dataclass
from functools import cache
from itertools import combinations, product

import numpy as np


@dataclass(frozen=True)
class CloudSession:
    """One selected session with client indices, host site, render sites and rental cost."""
    players: tuple[int, ...]
    host: int
    render_sites: tuple[int, ...]
    rental: float


def cloud_sessions(client_ms, backbone_ms, host_price, render_price, *, size,
                   render_capacity, max_render_ms, max_game_ms, groups=None):
    """Maximize sessions, then minimize rent. Rental units are private to each session.

    Each client's path visits a render site and the group's host. A render unit
    serves up to render_capacity clients at that site. Supplying groups limits
    the candidates, e.g. to a fixed batch for a comparison.
    """
    clients, routes, hosts, rents = (np.asarray(x, dtype=float) for x in
                                     (client_ms, backbone_ms, host_price, render_price))
    if clients.ndim != 2 or min(clients.shape) < 1:
        raise ValueError("client latency needs one row per player and one column per render site")
    players, sites = clients.shape
    if (hosts.ndim != 1 or len(hosts) == 0 or routes.shape != (sites, len(hosts))
            or rents.shape != (sites,) or not isinstance(size, (int, np.integer))
            or not isinstance(render_capacity, (int, np.integer)) or size < 1 or render_capacity < 1
            or not np.isfinite([max_render_ms, max_game_ms]).all()
            or min(max_render_ms, max_game_ms) < 0):
        raise ValueError("inconsistent sites, capacities, prices or latency thresholds")
    if any(not np.isfinite(x).all() or (x < 0).any() for x in (clients, routes, hosts, rents)):
        raise ValueError("latencies and prices must be finite and nonnegative")
    eligible = ((clients[:, :, None] <= max_render_ms)
                & (clients[:, :, None] + routes[None, :, :] <= max_game_ms))
    choices = [[np.flatnonzero(eligible[p, :, h]).tolist() for p in range(players)]
               for h in range(len(hosts))]
    by_player = [[] for _ in range(players)]
    if groups is None:
        groups = combinations(range(players), size)
    for group in groups:
        members = tuple(sorted(group))
        if (len(members) != size or len(set(members)) != size
                or any(not isinstance(p, (int, np.integer)) or p < 0 or p >= players for p in members)):
            raise ValueError("each candidate must contain distinct valid player indices")
        members = tuple(map(int, members))
        cheapest = None
        for h, paths in enumerate(choices):
            for sites_used in product(*(paths[p] for p in members)):
                used = np.bincount(sites_used, minlength=sites)
                units = (used + render_capacity - 1) // render_capacity
                cost = float(hosts[h] + units @ rents)
                if cheapest is None or cost < cheapest.rental:
                    cheapest = CloudSession(members, h, sites_used, cost)
        if cheapest is not None:
            mask = sum(1 << p for p in members)
            for p in members:
                by_player[p].append((mask, cheapest))

    @cache
    def pack(available):
        if available.bit_count() < size:
            return 0, 0., ()
        first = available & -available
        best = pack(available ^ first)
        for mask, session in by_player[first.bit_length()-1]:
            if available & mask != mask:
                continue
            count, cost, rest = pack(available ^ mask)
            candidate = count + 1, cost + session.rental
            if candidate[0] > best[0] or (candidate[0] == best[0] and candidate[1] < best[1]):
                best = (*candidate, (session, *rest))
        return best

    return pack((1 << players) - 1)[2]
