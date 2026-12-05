"""Check MGMatch's surrogate under oracle/noisy scores with exhaustive feasible optima."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from gamematch.matching.surrogate import recover_teams


def nonlinear_optimum(W, b, v, rules):
    # Variables are the 12 assignments x, the hidden activations y and
    # the binary activation indicators z. Bound W*x+b using 0 <= x <= 1.
    hidden = len(b)
    lower = b + np.minimum(W, 0).sum(0)
    upper = b + np.maximum(W, 0).sum(0)
    identity = np.eye(hidden)
    rows = np.vstack(
        [
            np.c_[W.T, -identity, 0 * identity],
            np.c_[-W.T, identity, -np.diag(lower)],
            np.c_[np.zeros((hidden, 12)), identity, -np.diag(upper)],
        ]
    )
    relu = LinearConstraint(rows, -np.inf, np.r_[-b, b - lower, np.zeros(hidden)])
    a = np.vstack([np.kron(np.eye(6), np.ones((1, 2))), np.tile(np.eye(2), (1, 6)), rules.A])
    assignments = LinearConstraint(
        np.pad(a, ((0, 0), (0, 2 * hidden))),
        np.r_[np.zeros(6), [2, 2], rules.lb],
        np.r_[np.ones(6), [2, 2], rules.ub],
    )
    sol = milp(
        np.r_[np.zeros(12), -v, np.zeros(hidden)],
        integrality=np.r_[np.ones(12), np.zeros(hidden), np.ones(hidden)],
        bounds=Bounds(0, np.r_[np.ones(12), np.maximum(upper, 0), np.ones(hidden)]),
        constraints=[assignments, relu],
        options={"mip_rel_gap": 0},
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return -sol.fun


def run():
    rng = np.random.default_rng(69)
    all_x = []
    # Two teams of two chosen among six players. Players 0,1 cannot play on
    # the same team. Player 2 on team 0 requires player 3 on team 1.
    A = np.zeros((3, 6, 2))
    A[0, [0, 1], 0] = 1
    A[1, [0, 1], 1] = 1
    A[2, 2, 0], A[2, 3, 1] = 1, -1
    rules = LinearConstraint(A.reshape(3, 12), -np.inf, [1, 1, 0])
    for left in itertools.combinations(range(6), 2):
        for right in itertools.combinations(sorted(set(range(6)) - set(left)), 2):
            x = np.zeros((6, 2))
            x[list(left), 0] = 1
            x[list(right), 1] = 1
            if np.all(rules.A @ x.ravel() <= rules.ub):
                all_x.append(x.ravel())
    valid = np.array(all_x)
    metrics = {}
    for _ in range(64):
        # A fixed architecture with independently drawn parameters provides
        # nonlinear assignment labels; no industrial engagement data is used.
        H = rng.normal(size=(12, 8))
        b = rng.normal(size=8)
        v = rng.normal(size=8)
        engagement = np.maximum(0, valid @ H + b) @ v
        best = engagement.argmax()
        assert np.isclose(nonlinear_optimum(H, b, v, rules), engagement[best], atol=1e-5)
        for name, weight in (("oracle", 1.0), ("quarter_signal", 0.25), ("noise", 0.0)):
            prob = weight * valid[best] + (1 - weight) * rng.uniform(size=12)
            labels = recover_teams(prob.reshape(6, 2), [2, 2], constraints=[rules])
            x = (labels[:, None] == np.arange(2)).ravel()
            equal = np.flatnonzero((valid == x).all(1))
            assert len(equal) == 1
            assert np.isclose(prob @ x, (valid @ prob).max())
            regret = engagement[best] - engagement[equal[0]]
            metrics.setdefault(name, []).append(regret)
    assert max(metrics["oracle"]) == 0
    return dict(
        seed=69,
        instances=64,
        feasible_assignments=len(valid),
        linear_mip_vs_enumeration_checks=192,
        relu_big_m_vs_enumeration_checks=64,
        arms={
            k: dict(optima=int(np.isclose(v, 0).sum()), mean_engagement_regret=float(np.mean(v)))
            for k, v in metrics.items()
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(run(), indent=2) + "\n", encoding="utf8")
