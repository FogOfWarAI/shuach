# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Shuach contributors

"""Event-driven reference policy for a single one-on-one matchmaking queue."""

import math
from collections import defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class _Ticket:
    player: object
    rating: float
    widen_at: float
    expires_at: float


def simulate_duel_queue(entrants, *, base_gap, widened_gap, widen_after, max_wait):
    """Serve (unique ID, arrival time, Elo-scale rating) entrants on one clock.

    At each arrival, widening threshold or deadline, the oldest waiting player
    chooses the nearest eligible opponent. Arrival ties follow input order.
    A pair may use widened_gap once its older player has waited widen_after.
    All same-time arrivals and inclusive matches precede deadline expiry.
    Equal gaps give a fixed-threshold policy. Arrival order need not be sorted.

    Return (matches, expired), where each match is (left, right, service_time)
    and each expiry is (player, deadline). Every entrant has exactly one exit.
    """
    if not all(math.isfinite(v) for v in (base_gap, widened_gap, widen_after, max_wait)):
        raise ValueError("queue thresholds and waits must be finite")
    if not 0 <= base_gap <= widened_gap or min(widen_after, max_wait) < 0:
        raise ValueError("require 0 <= base_gap <= widened_gap and nonnegative waits")

    arrivals = defaultdict(list)
    event_times = set()
    seen = set()
    for player, arrival, rating in entrants:
        if player in seen:
            raise ValueError("each entrant needs a unique ticket ID")
        arrival, rating = float(arrival), float(rating)
        deadline = arrival + max_wait
        if not all(math.isfinite(v) for v in (arrival, rating, deadline)):
            raise ValueError("entrant times and ratings must be finite")
        widen_at = arrival + widen_after
        arrivals[arrival].append(_Ticket(player, rating, widen_at, deadline))
        event_times.update((arrival, deadline))
        if base_gap < widened_gap and widen_at <= deadline:
            event_times.add(widen_at)
        seen.add(player)

    waiting = {}
    matches, expired = [], []
    for now in sorted(event_times):
        for ticket in arrivals.get(now, ()):
            waiting[ticket.player] = ticket
        for left in tuple(waiting):
            if left not in waiting:
                continue
            own = waiting[left]
            best, best_gap = None, math.inf
            for other in waiting.values():
                if other is own:
                    continue
                limit = widened_gap if now >= min(own.widen_at, other.widen_at) else base_gap
                gap = abs(own.rating - other.rating)
                # Iteration order breaks equal distances by arrival, then input order.
                if gap <= limit and gap < best_gap:
                    best, best_gap = other, gap
            if best is not None:
                matches.append((left, best.player, now))
                del waiting[left], waiting[best.player]
        for player, ticket in tuple(waiting.items()):
            if ticket.expires_at == now:
                expired.append((player, now))
                del waiting[player]
    return matches, expired
