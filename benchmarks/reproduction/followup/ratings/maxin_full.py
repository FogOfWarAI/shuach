"""Full transitive MaxInELO tuning grid with a compiled specialization of the author updates."""

import argparse
import hashlib
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits


@njit(cache=False)
def simulate(P, rewards, borda, inv0, mle, uniforms, initial_regret, explore, eta, normalizer, tau):
    n = len(P)
    T = 2000
    V = inv0.copy()
    ref = mle / (normalizer * np.max(np.abs(mle)))
    estimate = ref.copy()
    avg = np.zeros(n)
    grad = np.zeros(n)
    tmp = np.empty(n)
    candidate = np.empty(n, np.int64)
    regret = initial_regret
    for t in range(tau, T):
        if t % tau == 0:
            j = t // tau
            estimate += eta / j * grad
            offset = estimate - ref
            dist = np.sqrt(np.dot(offset, offset))
            if dist > 2:
                estimate = ref + 2 * offset / dist
            avg = (avg * (j - 1) + estimate) / j
            grad[:] = 0
        eligible = 0
        for i in range(n):
            possible = True
            for j in range(n):
                if i != j and avg[i] < avg[j]:
                    v = explore * np.sqrt(V[i, i] - V[i, j] - V[j, i] + V[j, j])
                    if avg[i] - avg[j] + v < 0:
                        possible = False
                        break
            if possible:
                candidate[eligible] = i
                eligible += 1
        if eligible < 1:
            raise ValueError("empty candidate set")
        x = candidate[0]
        y = x
        best = -1000.0
        for u in range(eligible):
            i = candidate[u]
            for v in range(u):
                j = candidate[v]
                # Preserve the arithmetic and loop tie ordering of the author code.
                val = explore * np.sqrt(V[i, i] - V[i, j] - V[j, i] + V[j, j])
                if val > best:
                    best = val
                    x = i
                    y = j
        prob = P[x, y]
        uniform = uniforms[t - tau]
        outcome = (uniform > 1 - prob) if prob <= 0.5 else (uniform <= prob)
        for i in range(n):
            tmp[i] = V[i, x] - V[i, y]
        divisor = 1 + (tmp[x] - tmp[y])
        for i in range(n):
            for j in range(n):
                V[i, j] -= tmp[i] * tmp[j] / divisor
        # The transitive release evaluates this gradient at its zero-initialized self.r.
        grad[x] += outcome - 0.5
        grad[y] -= outcome - 0.5
        regret += 0.5 * ((np.max(rewards) - rewards[x]) + (np.max(rewards) - rewards[y]))
    top = borda.max()
    rank = 0.0
    for i in range(n):
        if borda[i] == top:
            rank = max(rank, 1 / (1 + np.sum(avg > avg[i])))
    return rank, regret


def task(args):
    path, seed, probe = args
    M = np.load(path, allow_pickle=False)
    np.fill_diagonal(M, 0)
    P = (M + 1.0) / 2
    n = len(P)
    tau = int(0.7 * max(n, np.log(2000)))
    # common_funcs.inverseP clips exact 0/1 in place when deriving rewards.
    P[P == 0] = 0.01
    P[P == 1] = 0.99
    rewards = (np.log(P) - np.log(1 - P)).mean(axis=1)
    borda = P.mean(axis=1)
    V = 1e-6 * np.eye(n)
    E = np.eye(n)
    xs = []
    ys = []
    regret = 0.0
    arms = [(i, j) for i in range(n) for j in range(i)]
    py = random.Random(seed)
    rng = np.random.RandomState(seed)
    for _ in range(tau):
        i, j = py.choice(arms)
        y = rng.binomial(1, P[i, j])
        x = E[i] - E[j]
        xs.append(x)
        ys.append(y)
        V += np.outer(x, x)
        regret += 0.5 * ((rewards.max() - rewards[i]) + (rewards.max() - rewards[j]))
    if ys[0] == ys[1]:
        ys[1] = 1 - ys[0]
    with threadpool_limits(1):
        mle = (
            LogisticRegression(penalty=None, fit_intercept=False, solver="lbfgs")
            .fit(xs, ys)
            .coef_[0]
        )
        inverse = np.linalg.inv(V)
        uniforms = rng.random_sample(2000 - tau)
        rows = []
        for alpha in [1.0] if probe else [v / 5 for v in range(1, 11)]:
            for eta in [0.1] if probe else [0.01, 0.05, 0.1, 0.5, 1, 5]:
                for delta in [1] if probe else [1, 3, 5]:
                    rr, reg = simulate(
                        P, rewards, borda, inverse, mle, uniforms, regret, alpha, eta, delta, tau
                    )
                    rows.append((alpha, eta, delta, rr, reg))
    return path.stem, seed, rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("matrices", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--probe", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    reference = {
        r["game"]: r["seed_results"]
        for r in json.loads(a.reference.read_text())["rows"]
        if r["method"] == "MaxInELO"
    }
    reports = {}
    with ProcessPoolExecutor(a.workers) as pool:
        for game, seed, rows in pool.map(
            task, [(a.matrices / (g + ".npy"), s, a.probe) for g in reference for s in range(1, 6)]
        ):
            check = next(row[-2:] for row in rows if row[:3] == (1, 0.1, 1))
            np.testing.assert_allclose(
                check,
                reference[game][seed - 1],
                rtol=1e-10,
                atol=1e-12,
                err_msg=f"reference mismatch for {game} seed {seed}",
            )
            reports.setdefault(game, {})[str(seed)] = rows
            a.output.write_text(
                json.dumps(
                    {
                        "rounds": 2000,
                        "columns": [
                            "alpha",
                            "eta",
                            "delta",
                            "final_reciprocal_rank",
                            "final_regret",
                        ],
                        "reference_sha256": hashlib.sha256(a.reference.read_bytes()).hexdigest(),
                        "games": reports,
                    },
                    separators=(",", ":"),
                )
                + "\n",
                encoding="utf8",
            )
