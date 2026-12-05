"""Finite reference checks for the constructions of papers 48, 101, 178 and 204."""

import argparse
import itertools
import json
from collections import Counter
from fractions import Fraction
from math import comb
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.optimize import linear_sum_assignment, linprog
from scipy.stats import binom

from gamematch.matching.active_pairs import check_ranking, compare_layer
from gamematch.matching.preferences import latency_groups
from gamematch.matching.team_policies import release_equilibria


def hard_instances():
    matchings = [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))]
    rows = []
    for eps, eta1, eta2 in ((0.1, 0.001, 0.004), (0.15, 0.002, 0.009), (0.20, 0.002, 0.008)):
        for name in "ABC":
            gap = eps + eta1 if name == "A" else eps - eta1
            # Complete the three specified adjacent gaps additively. This
            # satisfies strong transitivity and the stochastic triangle inequality.
            vals = np.cumsum([0, gap, eta2, gap])
            if name == "C":
                vals = vals[[0, 2, 1, 3]]
            assert np.ptp(vals) < 0.5
            costs = [sum(int(abs(vals[i] - vals[j]) > eps) for i, j in m) for m in matchings]
            assert costs.index(min(costs)) == {"A": 2, "B": 0, "C": 1}[name]
            rows.append(dict(instance=name, epsilon=eps, eta1=eta1, eta2=eta2, costs=costs))
    # Compare many independent copies of the same bracket simultaneously.
    # Check the finite-budget majority/confidence probabilities against the
    # exact binomial law, including ties and the strict 2-epsilon boundary.
    rng = np.random.default_rng(48)
    comparison = []
    epsilon, delta = 0.08, 0.05
    probs = np.repeat([0.3, 0.46, 0.5, 0.54, 0.7], 512)
    pairs = list(zip(range(0, len(probs) * 2, 2), range(1, len(probs) * 2, 2)))
    res = compare_layer(
        pairs, lambda _: rng.random(len(pairs)) < probs, epsilon=epsilon, delta=delta
    )
    b = res["rounds"]
    c = np.arange(b + 1)
    conf = np.asarray(res["confident"])
    left = np.array(res["winners"]) == np.arange(0, len(probs) * 2, 2)
    for prob in np.unique(probs):
        pmf = binom.pmf(c, b, prob)
        mask = probs == prob
        comparison.append(
            dict(
                p=float(prob),
                empirical_left=float(left[mask].mean()),
                exact_left=float(pmf[c > b / 2].sum()),
                empirical_confident=float(conf[mask].mean()),
                exact_confident=float(pmf[abs(c / b - 0.5) > 2 * epsilon].sum()),
            )
        )
    # CHECK uses two perfect matching layers, with a non-adjacent
    # completion edge on the second layer. The supplied ranking is exact.
    scores = np.array([3.1, 2.45, 2.41, 1.60, 1.50, 0.65, 0.1, -0.70])

    def sample(pairs):
        left, right = np.asarray(pairs).T
        return rng.random(len(left)) < 1 / (1 + np.exp(scores[right] - scores[left]))

    checks = [check_ranking(range(8), sample, epsilon=0.04, delta=0.05) for _ in range(8)]
    return dict(
        matchings=matchings,
        cases=rows,
        algorithm2=dict(
            epsilon=epsilon,
            delta=delta,
            repeats_per_probability=512,
            rounds_per_comparison=b,
            probabilities=comparison,
        ),
        algorithm4=dict(
            skill_logits=scores.tolist(),
            repeats=len(checks),
            epsilon=0.04,
            delta=0.05,
            perfect_matching_rounds_per_run=checks[0]["rounds"],
            certificates_by_rank=np.sum([v["certified"] for v in checks], axis=0).tolist(),
            certificates_by_edge=np.sum(
                [v["adjacent_certificates"] for v in checks], axis=0
            ).tolist(),
        ),
    )


def average_cost(n, q, alpha, cap):
    states = [(s - h, h) for s in range(1, cap + 1) for h in range(s + 1)]
    index = {s: i for i, s in enumerate(states)}
    actions, costs = [], []
    for i, (low, high) in enumerate(states):
        pending = low + high
        possibilities = []
        if pending < cap:
            possibilities.append((0, 0))
        # Admit all compositions of every feasible match count, even when
        # waiting would violate the capacity rule.
        for num in range(1, pending // (2 * n) + 1):
            count = 2 * n * num
            for h in range(max(0, count - low), min(count, high) + 1):
                possibilities.append((count, h))
        for count, h in possibilities:
            lo, hi = low - count + h, high - h
            a = np.zeros(len(states))
            a[i] += 1
            a[index[(lo + 1, hi)]] -= 1 - q
            a[index[(lo, hi + 1)]] -= q
            # Among multiple simultaneous sessions, pair high types to
            # attain the smallest possible aggregate parity imbalance.
            costs.append(lo + hi + 2 * n * alpha * (h % 2))
            actions.append(a)
    A = np.array(actions).T
    sol = linprog(
        costs,
        A_eq=np.vstack((A, np.ones(len(costs)))),
        b_eq=np.r_[np.zeros(len(states)), 1.0],
        method="highs",
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.fun


def queues():
    rows = []
    for n, q in itertools.product((1, 2, 3), (0.1, 0.3, 0.5, 0.8)):
        threshold = 1 / (1 - (2 * q - 1) ** (2 * n))
        for multiplier in (0.5, 1, 2):
            alpha = threshold * multiplier
            lp = average_cost(n, q, alpha, 2 * n + 2)
            optimum = min(n, n - 0.5 + alpha * (1 - (2 * q - 1) ** (2 * n)) / 2)
            rows.append(
                dict(n=n, q=q, alpha=alpha, cap=2 * n + 2, occupation_lp=lp, theorem=optimum)
            )
    error = max(abs(v["occupation_lp"] - v["theorem"]) for v in rows)
    assert error < 1e-7
    # Recompute greedy cost by explicitly summing odd binomial terms. This
    # reference uses exact rational arithmetic, including the threshold ties.
    counts = Counter()
    grid = [Fraction(i, 8) for i in range(1, 8)]
    for n in (1, 2, 3, 5):
        odd = {
            q: sum(comb(2 * n, k) * q**k * (1 - q) ** (2 * n - k) for k in range(1, 2 * n, 2))
            for q in grid
        }
        alphas = {Fraction(1, 2), Fraction(2)} | {1 / (2 * v) for v in odd.values()}
        for qg, qp, alpha in itertools.product(grid, grid, alphas):

            def greedy_cost(q):
                return n - Fraction(1, 2) + alpha * odd[q]

            expected = tuple(
                name
                for name, ok in (
                    ("greedy", greedy_cost(qg) <= n),
                    ("patient", n <= greedy_cost(qp)),
                )
                if ok
            )
            actual = release_equilibria(n, qg, qp, alpha)
            assert expected == actual
            counts["+".join(actual) or "none"] += 1
    return dict(
        cases=rows,
        max_absolute_error=error,
        endogenous_arrivals=dict(rational_cases=sum(counts.values()), equilibria=dict(counts)),
    )


def roles():
    rng = np.random.default_rng(204)
    perms = np.array(list(itertools.permutations(range(8), 4)))
    slots = np.array([0, 1, 0, 1])
    rows = []
    for _ in range(128):
        skill = rng.integers(0, 41, 8)
        eligible = rng.random((8, 2)) < 0.65
        eligible[np.arange(4), slots] = True
        order = np.argsort(skill, kind="stable")
        # Role feasibility of each sorted interval is a distinct-representatives problem.
        windows = []
        for left in range(5):
            for r in range(left + 4, 9):
                group = order[left:r]
                feasible = eligible[group][:, slots].T
                a, b = linear_sum_assignment(~feasible)
                if feasible[a, b].all():
                    windows.append((int(np.ptp(skill[group])), set(group)))
                    break
        width = min(x[0] for x in windows)
        candidate = perms[eligible[perms, slots].all(1)]
        val = skill[candidate]
        # Team sums (p=1), mean absolute deviation (q=1), alpha=1.
        f = abs(val[:, :2].sum(1) - val[:, 2:].sum(1)) + abs(val - val.mean(1, keepdims=True)).mean(
            1
        )
        keep = np.zeros(len(candidate), bool)
        for w, g in windows:
            if w == width:
                keep |= np.isin(candidate, list(g)).all(1)
        assert width == int(np.ptp(val, axis=1).min())
        opt, approx = float(f.min()), float(f[keep].min())
        assert approx <= 8 * opt + 1e-10
        rows.append([opt, approx])
    ratio = max(b / a for a, b in rows if a)
    return dict(
        instances=len(rows),
        players=8,
        roles=2,
        k=2,
        p=1,
        q=1,
        alpha=1,
        theorem3_bound=8,
        worst_ratio=ratio,
        instances_returning_exact=sum(a == b for a, b in rows),
    )


def grid():
    # Figure 2 coordinates are one-based, with y increasing upward.
    G = nx.grid_2d_graph(range(1, 9), range(1, 6))
    G.remove_nodes_from([(3, 3), (4, 3), *((7, y) for y in range(1, 5))])
    players = [
        ((2, 4), "A"),
        ((3, 4), "A"),
        ((8, 2), "B"),
        ((3, 5), "ABC"),
        ((3, 2), "ABC"),
        ((5, 3), "BC"),
        ((6, 4), "BC"),
        ((6, 2), "BC"),
        ((6, 1), "AC"),
    ]
    d = np.array([[nx.shortest_path_length(G, u, v) for v, _ in players] for u, _ in players])
    mask = np.array([[z in choice for z in "ABC"] for _, choice in players])

    def diameter(ids):
        return max(
            d[i, j] for i, j in itertools.combinations(range(len(ids)), 2) if ids[i] == ids[j]
        )

    costs = [int(diameter(s)) for s in itertools.product(*(np.flatnonzero(row) for row in mask))]
    sol = {
        m: int(diameter(latency_groups(d, mask, method=m)))
        for m in ("minmax", "boundary_first", "exact")
    }
    assert sol["exact"] == min(costs)
    return dict(
        players=players,
        feasible_assignments=len(costs),
        exhaustive_optimum=min(costs),
        algorithms=sol,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(
        json.dumps(
            {"48": hard_instances(), "101": queues(), "178": grid(), "204": roles()}, indent=2
        )
        + "\n",
        encoding="utf8",
    )
