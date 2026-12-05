"""Replay the released EnMatch Table 8 CP-SAT solver, including both six-player budgets."""

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np


def run(release):
    code = release.resolve() / "code"
    sys.path.insert(0, str(code))
    import ortools
    from script.strategy import ortools_opt

    six = np.array([[0, *r] for r in itertools.combinations(range(1, 6), 2)])
    records = {}
    for path in sorted((code / "dataset").glob("*.csv")):
        n, k = map(int, path.name.split("_")[1:3])
        groups = n // (2 * k)
        count = 1000 if n == 6 else 6
        costs = {budget: [] for budget in ((2, 120) if n == 6 else (2,))}
        exact = {}
        for budget, series in costs.items():
            proven = 0
            with path.open() as stream:
                for line in itertools.islice(stream, count):
                    raw = line.split("@", 1)[0]
                    players = np.fromstring(raw, sep=",", dtype=int)
                    assignment, objective = ortools_opt.run(
                        players.tolist(), k, 2 * groups, max_time_in_seconds=budget
                    )
                    if sorted(assignment.ravel()) != sorted(players):
                        raise ValueError("released solver returned an invalid partition")
                    measured = int(np.abs(assignment[:, 0].sum(1) - assignment[:, 1].sum(1)).sum())
                    assert measured == objective
                    if n == 6:
                        optimum = np.min(abs(2 * players[six].sum(1) - players.sum()))
                        assert measured == optimum
                        proven += 1
                    series.append(measured)
            if n == 6:
                exact[budget] = proven
        records[n] = dict(
            pools_per_budget=count,
            seconds_upper_limits=list(costs),
            mean_cost={b: float(np.mean(s)) for b, s in costs.items()},
            checked_against_exhaustive_optimum=exact,
            first_six_costs={b: s[:6] for b, s in costs.items()},
        )
    return dict(
        release="347a27d2f02fd12835a514269330e2e548c623b1",
        ortools_version=ortools.__version__,
        workers=8,
        instances=records,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("release", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(run(a.release), indent=2) + "\n", encoding="utf8")
