"""Xu, Yu and Wu: original normalized-rate CTMC figures and packing histograms."""

import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar


def step(state, arrival, rule):
    if rule == "zone":
        for i, other in enumerate(state):
            if abs(arrival) == 3 or abs(other) in (3, abs(arrival)):
                return state[:i] + state[i + 1 :]
        return (*state, arrival)
    state = (*state, arrival)
    solo = [i for i, p in enumerate(state) if abs(p) == 1]
    duo = [i for i, p in enumerate(state) if abs(p) == 2]
    if len(duo) == 2:
        remove = duo
    elif len(solo) == 4:
        remove = solo
    elif rule != "separate" and duo and len(solo) >= 2:
        remove = duo + (solo[-2:] if rule == "lifo" else solo[:2])
    else:
        return state
    return tuple(p for i, p in enumerate(state) if i not in remove)


def reachable(start, types, rule, tagged):
    states = list(dict.fromkeys(start))
    queue = deque(states)
    seen = set(states)
    while queue:
        state = queue.popleft()
        for arrival in types:
            nxt = step(state, arrival, rule)
            if nxt not in seen and (not tagged or min(nxt, default=0) < 0):
                states.append(nxt)
                seen.add(nxt)
                queue.append(nxt)
    return states


def kernel(states, types, rates, rule):
    ids = {s: i for i, s in enumerate(states)}
    matrix = np.zeros((len(states), len(states)))
    for i, state in enumerate(states):
        for newcomer, rate in zip(types, rates):
            dest = ids.get(step(state, newcomer, rule))
            if dest is not None:
                matrix[i, dest] += rate / sum(rates)
    return matrix


def moments(rates, rule):
    types = list(range(1, len(rates) + 1))
    states = reachable([()], types, rule, False)
    system = kernel(states, types, rates, rule).T - np.eye(len(states))
    system[-1] = 1.0
    stationary = np.linalg.solve(system, [0.0] * (len(states) - 1) + [1.0])
    entry = [[step(s, -t, rule) for s in states] for t in types]
    tagged = reachable(
        [s for row in entry for s in row if min(s, default=0) < 0], types, rule, True
    )
    matrix = kernel(tagged, types, rates, rule)
    residual = np.eye(len(tagged)) - matrix
    mean = np.linalg.solve(residual, np.ones(len(tagged)) / sum(rates))
    # Exponential interarrival time is independent of the next arrival type.
    second = np.linalg.solve(residual, 2 * mean / sum(rates))
    lookup = {s: i for i, s in enumerate(tagged)}
    expected = []
    for row in entry:
        included = [(j, lookup[s]) for j, s in enumerate(row) if s in lookup]
        expected.append([sum(stationary[j] * v[i] for j, i in included) for v in (mean, second)])
    weight = np.array(rates) * (np.array(types) if rule != "zone" else 1)
    m, m2 = np.average(expected, weights=weight, axis=0)
    return {"mean": m, "variance": m2 - m * m, "type_means": np.asarray(expected)[:, 0].tolist()}


def side(a, b):
    c = 1 - a - b
    return (
        1 / (2 * (a + c - b))
        + 1 / (2 * (b + c - a))
        + 1
        - 1 / (2 * c)
        - (a + b + 2 * c) / (2 * (2 * a * b + a * c + b * c + c * c))
    )


def printed_variances(a):
    b = (1 - a) / 2
    return {
        "separate": (3 * a * a - a * b + 11 * b * b) / (2 * a * b),
        "fifo": (
            (7 * a * a + a * b + 4 * b * b) / (2 * a * (a + b) ** 3)
            - (2 * a * b**3 + 3 * b**4) / (a * (a + b) ** 4)
            - 1.5**2
        ),
        "lifo": (
            (5 * a**3 * b + 7 * a * a * b * b + 10 * a * b**3 + 2 * b**4)
            / (2 * a * (a + b) ** 3 * (a * a + 2 * a * b + 2 * b * b))
            + (8 * a * a + 7 * a * b) / (2 * (a + b) ** 4)
            - 1.5**2
        ),
    }


def run():
    fractions = np.linspace(0.02, 0.98, 49)
    queue = {}
    for rule in ("fifo", "lifo", "separate"):
        queue[rule] = [moments([x, (1 - x) / 2], rule) for x in fractions]
    best = minimize_scalar(
        lambda x: moments([x, (1 - x) / 2], "separate")["variance"],
        method="bounded",
        bounds=(0.001, 0.999),
    )
    rng = np.random.default_rng(2021)
    histograms = {}
    edges = np.linspace(0.0, 8.0, 33)
    for a in (0.2, 0.5, 0.8):
        duo = (1 - a) / 2
        times = np.cumsum(rng.exponential(1 / (a + duo), 200000))
        solo = rng.uniform(size=len(times)) < a / (a + duo)
        packed = ~solo
        packed[np.flatnonzero(solo)[1::2]] = True
        values = np.diff(times[packed])
        reference = rng.exponential(2.0, len(values))
        histograms[a] = {
            "packed_mean": values.mean(),
            "poisson_mean": reference.mean(),
            "packed": np.histogram(values, edges)[0].tolist(),
            "poisson": np.histogram(reference, edges)[0].tolist(),
        }
    zone = []
    for a in (0.1, 0.2, 0.4, 0.6, 0.8):
        for b in (0.1, 0.2, 0.3, 0.4):
            c = 1 - a - b
            if c <= 1e-10:
                continue
            result = moments([a, b, c], "zone")
            ratio = result["type_means"][2] / result["type_means"][1]
            eq23 = (a + c) * (b + c) / (2 * a * a + 2 * a * b + 4 * a * c + b * c + c * c)
            zone.append(
                {"a": a, "b": b, "c": c, "mean": result["mean"], "ratio": ratio, "equation23": eq23}
            )
    return {
        "figure5": {
            "solo_rate": fractions.tolist(),
            "tagged_queue": queue,
            "paper_equations7_9_10": [printed_variances(a) for a in fractions],
            "tagged_minimum_rate": best.x,
            "equation7_minimizer": minimize_scalar(
                lambda a: printed_variances(a)["separate"], bounds=(0.001, 0.999), method="bounded"
            ).x,
            "equation11": 2 * np.sqrt(33.0) - 11.0,
        },
        "figure6": {"histogram_edges": edges.tolist(), "results": histograms},
        "figures9_10": {
            b: [[a, side(a, b)] for a in np.linspace(0.0, 0.49, 50)] for b in (0.1, 0.3, 0.4)
        },
        "figures12_13": zone,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2) + "\n", encoding="utf8")
