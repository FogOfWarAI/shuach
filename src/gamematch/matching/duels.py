# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Shuach contributors

"""Fixed-pool opponent selection for one-on-one games."""

import math
from itertools import islice
from numbers import Integral


def pair_duels(ratings, recent_results, *, window=4, scale=400.0):
    """Pair adjacent desired-opponent ratings (Yuksel 2024, sections 4.1–4.2).

    ratings maps queued player IDs to Elo-scale ratings. recent_results maps
    IDs to a sequence of completed 0/1 outcomes, oldest first; missing players
    have empty histories. Only the last window games influence the 50% target.
    window=0 pairs by rating alone. Equal targets retain input mapping order.
    For an odd pool the final sorted player remains unpaired. Returns a list
    of (left, right) ID tuples; no history or rating is mutated.
    """
    if isinstance(window, bool) or not isinstance(window, Integral) or window < 0:
        raise ValueError("window must be a nonnegative integer")
    window = int(window)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("scale must be positive and finite")

    def target(player):
        rating = float(ratings[player])
        if not math.isfinite(rating):
            raise ValueError("ratings must be finite")
        if not window:
            return rating
        history = recent_results.get(player, ())
        recent = list(islice(reversed(history), min(len(history), window)))
        if any(result not in (0, 1) for result in recent):
            raise ValueError("recent duel outcomes must be binary (0 or 1)")
        wins = sum(int(result) for result in recent)
        # Eq. 25 for a 50% target, followed by the inverse Elo link, Eq. 26.
        # The numerator and denominator of (1-p)/p stay positive at all streak lengths.
        loss_mass = window + 1 - len(recent) + 2 * wins
        win_mass = window + 1 + len(recent) - 2 * wins
        return rating + scale * math.log10(loss_mass / win_mass)

    ordered = sorted(ratings, key=target)
    return list(zip(ordered[::2], ordered[1::2]))
