"""Check Wang and Wu Eqs. 9 and 11 against Algorithm 3's local wakeup rule."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from gamematch.matching.latency_markov import latency_walk
from gamematch.matching.preferences import latency_groups


def stationary(generator):
    system = generator.T.copy()
    system[-1] = 1.0
    rhs = np.zeros(len(system))
    rhs[-1] = 1.0
    return np.linalg.solve(system, rhs)


def run():
    points = np.array([0, 2, 7, 3, 5, 9])
    distance = np.abs(points[:, None] - points)
    rows = []
    for groups in (2, 3):
        mask = np.ones((len(points), groups), dtype=bool)
        mask[:groups] = np.eye(groups, dtype=bool)
        choices = [np.flatnonzero(row) for row in mask]
        states = list(product(*choices))
        index = {s: i for i, s in enumerate(states)}

        def objective(labels):
            return max(
                distance[i, j]
                for i in range(len(labels))
                for j in range(i + 1)
                if labels[i] == labels[j]
            )

        costs = np.array([objective(s) for s in states])
        for beta in (0.0, 0.25, 1.0):
            literal, local = np.zeros((2, len(states), len(states)))
            for i, state in enumerate(states):
                for user, allowed in enumerate(choices):
                    adjacent = [
                        index[state[:user] + (z,) + state[user + 1 :]]
                        for z in allowed
                        if z != state[user]
                    ]
                    if not adjacent:
                        continue
                    weight = np.exp(beta * (costs[i] - costs[adjacent]))
                    literal[i, adjacent] = weight
                    local[i, adjacent] = weight / weight.sum()
            for generator in (literal, local):
                generator -= np.diag(generator.sum(axis=1))
            eq9 = np.exp(-beta * (costs - costs.min()))
            eq9 /= eq9.sum()
            pi_literal, pi_local = stationary(literal), stationary(local)
            _, path = latency_walk(distance, mask, beta=beta, steps=30000, seed=178)
            rows.append(
                {
                    "groups": groups,
                    "states": len(states),
                    "beta": beta,
                    "optimal_diameter": int(costs.min()),
                    "minmax": int(objective(latency_groups(distance, mask))),
                    "boundary_first": int(
                        objective(latency_groups(distance, mask, method="boundary_first"))
                    ),
                    "eq9_expected_diameter": float(eq9 @ costs),
                    "eq11_stationary_expected_diameter": float(pi_literal @ costs),
                    "algorithm3_stationary_diameter": float(pi_local @ costs),
                    "algorithm3_sample_diameter": float(path[1001:].mean()),
                    "eq9_balance_residual_on_eq11": float(np.max(abs(eq9 @ literal))),
                }
            )
    return {
        "coordinates": points.tolist(),
        "events": 30000,
        "burn_in": 1000,
        "seed": 178,
        "stationary_cases": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2) + "\n")
