# SPDX-License-Identifier: Apache-2.0
"""Engagement-optimized one-on-one matching (Chen et al., 2017)."""

from itertools import combinations
from math import isclose, isfinite

import networkx as nx


def pair_eomm(players, outcome_probabilities, churn_probability):
    """Minimize expected total churn over maximum-cardinality duel pairings.

    outcome_probabilities(left, right) returns left win, draw, loss probabilities.
    churn_probability(player, result) predicts churn conditional on the player's
    history and hypothetical result ("win", "draw", "loss"). Callers supply
    fitted predictors. An odd pool leaves one player waiting at zero edge cost.
    """
    players = list(players)
    if len(set(players)) != len(players):
        raise ValueError("queued player IDs must be unique")
    outcomes = ("win", "draw", "loss")
    risks = []
    for player in players:
        values = tuple(float(churn_probability(player, result)) for result in outcomes)
        if any(not 0 <= value <= 1 for value in values):
            raise ValueError("churn probabilities must be in [0, 1]")
        risks.append(values)

    graph = nx.Graph()
    graph.add_nodes_from(range(len(players)))
    for i, j in combinations(graph.nodes, 2):
        probs = tuple(map(float, outcome_probabilities(players[i], players[j])))
        if (len(probs) != 3 or any(not isfinite(p) or not 0 <= p <= 1 for p in probs)
                or not isclose(sum(probs), 1.0, abs_tol=1e-7)):
            raise ValueError("expected three outcome probabilities summing to one")
        cost = sum(p * (a + b) for p, a, b in zip(probs, risks[i], reversed(risks[j])))
        graph.add_edge(i, j, weight=cost)
    pairs = sorted(sorted(edge) for edge in nx.min_weight_matching(graph))
    return [(players[i], players[j]) for i, j in pairs]
