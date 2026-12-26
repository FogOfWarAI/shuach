# SPDX-License-Identifier: Apache-2.0
"""Active threshold matching for a supplied ranking (Ferchichi et al., 2024)."""

from math import ceil, log, pi, sqrt
from numbers import Integral

import numpy as np


def compare_layer(pairs, play_round, *, epsilon, delta):
    """Apply Ferchichi et al. Appendix F Algorithm 2 to disjoint pairs in parallel.

    Each callback returns one binary left-player win per pair. The paper
    assigns exact ties to the right player and requires a strict 2ε majority
    margin to mark a result confident. Delta is the per-comparator parameter.
    """
    pairs = tuple(tuple(pair) for pair in pairs)
    if (not pairs or not np.isfinite(epsilon) or epsilon <= 0 or not 0 < delta < 1
            or any(len(pair) != 2 for pair in pairs)
            or len({p for pair in pairs for p in pair}) != 2 * len(pairs)):
        raise ValueError("expected disjoint pairs, positive finite epsilon and 0 < delta < 1")
    budget = ceil(2 * log(2 / delta) / epsilon**2)
    wins = np.zeros(len(pairs), dtype=np.int64)
    for _ in range(budget):
        outcomes = np.asarray(list(play_round(pairs)))
        if outcomes.shape != wins.shape or not np.isin(outcomes, (0, 1)).all():
            raise ValueError("one binary outcome per pair required")
        wins += outcomes.astype(np.int64)
    fraction = wins / budget
    return {"rounds": budget, "left_wins": wins.tolist(),
            "winners": [pair[0 if p > .5 else 1] for pair, p in zip(pairs, fraction)],
            "confident": (np.abs(fraction - .5) > 2 * epsilon).tolist()}


def check_ranking(ranking, play_round, *, epsilon, delta):
    """Appendix Algorithm 4: certify a rank by its actual adjacent comparisons.

    Ranking is strongest first and is assumed epsilon-correct by the paper.
    Endpoints require just their existing
    neighbor. Cover the entire even pool in both physical matching layers.
    The filler pair on the odd layer supplies no evidence to CHECK.
    """
    players = tuple(ranking)
    n = len(players)
    if n < 2 or n % 2 or len(set(players)) != n or not 0 < delta < 1:
        raise ValueError("expected an even distinct ranking and 0 < delta < 1")
    good_edges = [False] * (n - 1)
    rounds = 0
    for parity in (0, 1):
        positions = range(parity, n - 1, 2)
        pairs = [(players[i], players[i + 1]) for i in positions]
        if not pairs:
            continue
        if parity:
            pairs.append((players[0], players[-1]))
        result = compare_layer(pairs, play_round, epsilon=2 * epsilon, delta=delta / (n + 1))
        rounds += result["rounds"]
        for i, winner, certain in zip(positions, result["winners"], result["confident"]):
            good_edges[i] = certain and winner == players[i]
    return {
        "rounds": rounds,
        "adjacent_certificates": good_edges,
        "certified": [
            (i == 0 or good_edges[i - 1]) and (i == n - 1 or good_edges[i]) for i in range(n)
        ],
    }


def _component_choices(start, stop):
    """All maximum-cardinality matchings of a path [start,stop), as left endpoints."""
    if (stop - start) % 2 == 0:
        yield tuple(range(start, stop, 2))
    else:
        for unmatched in range(start, stop, 2):
            yield (*range(start, unmatched, 2), *range(unmatched+1, stop, 2))


def _path_matching(eligible, priorities):
    chosen = []
    start = 0
    for i in range(len(eligible) + 1):
        if i < len(eligible) and eligible[i]:
            continue
        choices = _component_choices(start, i + 1)
        chosen.extend(min(choices, key=lambda edges: max((priorities[e] for e in edges),
                                                          default=-float("inf"))))
        start = i+1
    return chosen


def learn_gaps(ranking, play_round, *, epsilon=.1, delta=.05, max_rounds=20000):
    """Sample perfect matchings until a maximum set of close edges is certified.

    ranking is strongest first. play_round(pairs) returns binary left-player wins.
    A pair is close when the stronger player's win probability is <= 0.5 + epsilon.
    Implements SampleMatching/GapEstimation with a time-uniform Hoeffding bound.
    A round cap returns the current matching with certified=False.
    """
    players = tuple(ranking)
    n = len(players)
    if (n < 2 or n % 2 or len(set(players)) != n or not 0 < delta < 1
            or not 0 <= epsilon < .5 or isinstance(max_rounds, bool)
            or not isinstance(max_rounds, Integral) or max_rounds < 1):
        raise ValueError("expected an even distinct ranking and valid sampling parameters")
    counts = np.zeros(n-1, dtype=int)
    wins = np.zeros(n-1, dtype=int)
    lower, upper = np.full(n-1, -np.inf), np.full(n-1, np.inf)
    threshold = .5 + epsilon

    def complete(edges):
        pairs = [(i, i+1) for i in edges]
        used = {p for pair in pairs for p in pair}
        remaining = [p for p in range(n) if p not in used]
        return pairs + list(zip(remaining[::2], remaining[1::2]))

    def ids(pairs):
        return [(players[i], players[j]) for i, j in pairs]

    for t in range(1, max_rounds+1):
        candidate = _path_matching(lower <= threshold, lower)
        pairs = complete(candidate)
        outcomes = list(play_round(ids(pairs)))
        if len(outcomes) != n//2 or any(y not in (0, 1) for y in outcomes):
            raise ValueError("one binary outcome per pair required")
        for (i, j), y in zip(pairs, outcomes):
            if j == i+1:
                counts[i] += 1
                wins[i] += y
                k = counts[i]
                radius = sqrt(log((n-1) * pi**2 * k**2 / (3*delta)) / (2*k))
                lower[i] = max(lower[i], wins[i]/k - radius)
                upper[i] = min(upper[i], wins[i]/k + radius)
        candidate = _path_matching(lower <= threshold, lower)
        certified = _path_matching(upper <= threshold, upper)
        if len(certified) == len(candidate):
            return {"pairs": ids(complete(certified)), "rounds": t, "certified": True}
    return {"pairs": ids(complete(candidate)), "rounds": max_rounds, "certified": False}


def learn_ranking(players, play_round, *, delta=.05, max_comparisons=10000):
    """Infer a ranking from noisy rounds with an odd-even transposition network.

    Every physical round covers the full pool including positions outside the
    current comparator layer. This alternative to Cascading AKS uses more layers
    but supports arbitrary even pool sizes. A simultaneous confidence sequence
    decides each comparator. Hitting the cap uses its empirical majority and
    clears the certification flag. Exact ties cannot be certified.
    """
    order = list(players)
    n = len(order)
    if (n < 2 or n % 2 or len(set(order)) != n or not 0 < delta < 1
            or isinstance(max_comparisons, bool) or not isinstance(max_comparisons, Integral)
            or max_comparisons < 1):
        raise ValueError("invalid pool, confidence or comparison limit")
    rounds, certified = 0, True
    for phase in range(n):
        positions = list(range(phase % 2, n-1, 2))
        if not positions:
            continue
        pairs = [(order[i], order[i+1]) for i in positions]
        if phase % 2:
            pairs.append((order[0], order[-1]))
        wins = np.zeros(len(positions), dtype=int)
        decided = np.zeros(len(positions), dtype=bool)
        swap = np.zeros_like(decided)
        for k in range(1, max_comparisons+1):
            draws = list(play_round(pairs))
            if len(draws) != n//2 or any(y not in (0, 1) for y in draws):
                raise ValueError("one binary outcome per pair required")
            rounds += 1
            wins += draws[:len(positions)]
            radius = sqrt(log(n*(n-1)*pi**2*k**2/(6*delta))/(2*k))
            lower = wins/k - radius
            upper = wins/k + radius
            swap |= ~decided & (upper < .5)
            decided |= (lower > .5) | (upper < .5)
            if decided.all():
                break
        if not decided.all():
            certified = False
            swap |= ~decided & (wins/k < .5)
        for i, should_swap in zip(positions, swap):
            if should_swap:
                order[i], order[i+1] = order[i+1], order[i]
    return {"ranking": order, "rounds": rounds, "certified": certified}
