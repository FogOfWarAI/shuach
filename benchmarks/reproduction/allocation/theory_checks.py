"""Finite checks of explicit constructions in three theoretical matchmaking papers."""

import argparse
import json
from itertools import combinations, combinations_with_replacement
from pathlib import Path

import numpy as np

from gamematch.matching.active_pairs import learn_gaps
from gamematch.matching.team_policies import interval_partition


def pairings(ids):
    if not ids:
        yield []
        return
    for j in range(1, len(ids)):
        for rest in pairings(ids[1:j] + ids[j + 1 :]):
            yield [(ids[0], ids[j]), *rest]


def ranking_examples():
    cases = []
    for figure, n in ((1, 8), (2, 4)):
        eps, small, difference = 0.2, 0.02, 0.1
        gaps = np.full((n, n), small)
        if figure == 1:
            gaps[0, 1:] = eps + small / 2
            gaps[0, 1] = eps - small / 2
        else:
            gaps[np.triu_indices(n, 1)] = eps + small
            gaps[0, 1] = gaps[2, 3] = eps - difference
            gaps[1, 2] = difference + small
        outcomes = {}
        for pair in pairings(list(range(n))):
            cost = sum(int(gaps[a, b] > eps) for a, b in pair)
            outcomes[cost] = outcomes.get(cost, 0) + 1
            if cost == 0:
                assert (0, 1) in pair
        rng = np.random.default_rng(48)

        def play(match):
            return [int(rng.random() < 0.5 + gaps[i, j]) for i, j in match]

        result = learn_gaps(range(n), play, epsilon=eps, delta=0.05, max_rounds=200000)
        cases.append(
            {
                "figure": figure,
                "epsilon": eps,
                "eta": small,
                "delta_gap": difference,
                "all_perfect_matching_costs": outcomes,
                "known_rank_run": result,
            }
        )
    return cases


def stationary(n, q, alpha, policy):
    # State is the number of waiting low and high players immediately after
    # release. Count waiting costs after arrivals and include both teams' penalty.
    states, transitions, costs = [(0, 0)], [], []
    for low, high in states:
        future, expected = [], 0.0
        for add, chance in ((0, 1 - q), (1, q)):
            pending_low, pending_high = low + 1 - add, high + add
            imbalance = 0
            if pending_low + pending_high == 2 * n and (
                policy == "greedy" or pending_high % 2 == 0
            ):
                imbalance = pending_high % 2
                pending_low, pending_high = 0, 0
            elif pending_low + pending_high > 2 * n:
                pending_low, pending_high = pending_low % 2, pending_high % 2
            dest = (pending_low, pending_high)
            if dest not in states:
                states.append(dest)
            future.append((states.index(dest), chance))
            expected += chance * (pending_low + pending_high + 2 * n * imbalance * alpha)
        transitions.append(future)
        costs.append(expected)
    matrix = np.eye(len(states))
    for i, row in enumerate(transitions):
        for j, probability in row:
            matrix[j, i] -= probability
    matrix[-1] = 1.0
    pi = np.linalg.solve(matrix, [0.0] * (len(states) - 1) + [1.0])
    return float(pi @ costs)


def binary_queue():
    discrepancies = []
    for n in (1, 2, 3, 5):
        for q in (0.01, 0.1, 0.33, 0.5, 0.8, 0.99):
            threshold = 1 / (1 - (2 * q - 1) ** (2 * n))
            for alpha in (threshold * 0.5, threshold, threshold * 2):
                greedy = stationary(n, q, alpha, "greedy")
                patient = stationary(n, q, alpha, "patient")
                analytic = n - 0.5 + alpha * (1 - (2 * q - 1) ** (2 * n)) / 2
                discrepancies.append(max(abs(greedy - analytic), abs(patient - n)))
    return {
        "configurations": len(discrepancies),
        "policies_per_configuration": 2,
        "max_error_against_theorem_3_3": max(discrepancies),
    }


def partitions():
    # Fix the identity 0 in the first game and the first member of each game in
    # its first team to remove symmetric versions of the same assignment.
    choices = []
    for others in combinations(range(1, 8), 3):
        games = [(0, *others), tuple(i for i in range(1, 8) if i not in others)]
        for a in range(1, 4):
            for b in range(1, 4):
                games_split = []
                for group, partner in zip(games, (a, b)):
                    pair = (group[0], group[partner])
                    games_split.append((pair, tuple(j for j in group if j not in pair)))
                choices.append(games_split)
    choices = np.array(choices)
    results = []
    for p, q, alpha in ((1, 1, 0.5), (1, 2, 1), (2, 2, 1), (2, 3, 2)):
        bound = 2 * 2 ** (1 / q) * (1 + alpha)
        worst, cases = 1.0, 0
        for values in combinations_with_replacement(range(4), 8):
            skills = np.array(values)

            def cost(games):
                x = skills[np.asarray(games)]
                team = np.linalg.norm(x, ord=p, axis=-1)
                uniformity = (np.abs(x - x.mean(axis=(-1, -2), keepdims=True)) ** q).mean(
                    axis=(-1, -2)
                ) ** (1 / q)
                return (alpha * np.abs(team[..., 0] - team[..., 1]) + uniformity).max(axis=-1)

            exact = cost(choices).min()
            approx = cost(interval_partition(skills, 2, p=p))
            if exact:
                worst = max(worst, approx / exact)
            elif approx != 0:
                raise AssertionError("positive cost on a zero-optimum instance")
            cases += 1
        results.append(
            {
                "p": p,
                "q": q,
                "alpha": alpha,
                "multisets": cases,
                "partitions_per_multiset": len(choices),
                "largest_ratio": worst,
                "theorem_5_bound": bound,
            }
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = {"48": ranking_examples(), "101": binary_queue(), "204": partitions()}
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")
