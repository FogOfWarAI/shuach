"""Solve the two Figure 2 engagement models with open-source HiGHS at T=1000."""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

PAIRS = tuple(combinations_with_replacement(range(4), 2))
HORIZON = 1000
RELEASE_HASHES = {
    "Figure2_table.py": "369bc16060a49ef4a242ded0e8f2f647e049087d31d54d855ad190b38cc3c5a9",
    "botone.csv": "067eafca185dc6b9374af8494f2e216d3f9003e4e03fd2617792c20a942dc005",
    "bottwo.csv": "ebf5ca0ad982df6411e59775facb8b1bb89f4091fb8e401c5fd54c630b2dd2f0",
}


def equations(alpha, bot_loss, horizon=HORIZON):
    # Each period has four populations and ten symmetric human-to-human flows.
    # The two nonzero bot flows equal alpha times their eligible population.
    per = 4 + len(PAIRS)
    flow, transition = np.zeros((4, per)), np.zeros((4, per))
    eligibility = np.array([0, alpha, 0, alpha])
    flow[:, :4] = np.diag(eligibility - 1)
    transition[0, 1] = transition[2, 3] = alpha * (1 - bot_loss)
    for k, (i, j) in enumerate(PAIRS, 4):
        flow[i, k] = flow[j, k] = 1
        directions = [(i, j)] if i == j else [(i, j), (j, i)]
        for player, opponent in directions:
            # Author's high type always beats low; within-type wins have probability 1/2.
            win = 0.5 if player // 2 == opponent // 2 else float(player < 2)
            transition[2 * (player // 2), k] += win
            if player % 2 == 0:
                transition[player + 1, k] += 1 - win
    select = np.eye(4, per)
    identity = sparse.eye(horizon, format="csr")
    prev = sparse.eye(horizon - 1, horizon, format="csr")
    following = sparse.eye(horizon - 1, horizon, k=1, format="csr")
    constraints = sparse.vstack(
        (
            sparse.kron(identity, flow),
            sparse.kron(following, select) - sparse.kron(prev, transition),
            sparse.kron(sparse.csr_matrix(([1], ([0], [0])), shape=(1, horizon)), select),
        ),
        format="csr",
    )
    objective = np.zeros((horizon, per))
    objective[1:, :4] = -1
    return constraints, objective.ravel()


def solve(system, fraction):
    matrix, objective = system
    rhs = np.zeros(matrix.shape[0])
    rhs[-4:] = [fraction, fraction, 1 - fraction, 1 - fraction]
    # Total mass starts at two and can only decrease. The author's redundant
    # per-variable upper bound of 100 can therefore be dropped. Scale all
    # masses together on retry to resolve tiny populations far into the horizon.
    for method, scale in (("highs", 1), ("highs", 1000), ("highs-ipm", 1)):
        result = linprog(objective, A_eq=matrix, b_eq=rhs * scale, bounds=(0, None), method=method)
        if result.success:
            return -result.fun / scale
    raise ValueError(f"fraction={fraction}: {result.message}")


def same_type_baseline(alpha, bot_loss, fraction):
    # Same-skill policy in the release pairs identical states only.
    state = np.array([fraction, fraction, 1 - fraction, 1 - fraction])
    total = 0.0
    for _ in range(1, HORIZON):
        wins = 0.5 * state[::2] + (0.5 * (1 - alpha) + (1 - bot_loss) * alpha) * state[1::2]
        losses = 0.5 * state[::2]
        state = np.column_stack((wins, losses)).ravel()
        total += state.sum()
    return total


def solve_rate(job):
    alpha, loss, fractions, cache_path = job
    if cache_path and cache_path.exists():
        return json.loads(cache_path.read_text())
    system = equations(alpha, loss)
    values = [solve(system, f) for f in fractions]
    if cache_path:
        temp = cache_path.with_suffix(".tmp")
        temp.write_text(json.dumps(values, allow_nan=False))
        temp.replace(cache_path)
    return values


def evaluate(release, full=False, workers=1, scratch=None):
    for path, expected in RELEASE_HASHES.items():
        content = (release / path).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"expected author release e25ddb7, input differs: {path}")
    results = {}
    for name, limit in (("botone", 25), ("bottwo", 41)):
        with (release / (name + ".csv")).open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        # Recompute published objective at each released alpha. Also re-optimize
        # the entire discrete grid at the balanced composition (or every row with --full).
        scores = {}
        jobs = []
        for ai in range(limit + 1):
            alpha = ai / 100
            loss = alpha if name == "botone" else 1 - np.sqrt(1 - alpha)
            fractions = [
                float(row["fraction"])
                for row in rows
                if full
                or float(row["fraction"]) == 0.5
                or ai == round(100 * float(row["optimalalpha"]))
            ]
            cache_path = None
            if scratch:
                scratch.mkdir(parents=True, exist_ok=True)
                cache_path = scratch / f"{name}-{ai}-full{int(full)}.json"
            jobs.append((alpha, loss, fractions, cache_path))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for ai, values in enumerate(pool.map(solve_rate, jobs)):
                scores.update({(f, ai): v for f, v in zip(jobs[ai][2], values, strict=True)})
        checks = []
        for row in rows:
            f = float(row["fraction"])
            published = float(row["optimalengage"])
            ai = round(100 * float(row["optimalalpha"]))
            item = {
                "fraction": f,
                "released_optimal_alpha": ai / 100,
                "published": published,
                "open_solver_at_released_alpha": scores[f, ai],
            }
            if full or f == 0.5:
                best = max(range(limit + 1), key=lambda i: scores[f, i])
                base_alpha = float(row["SBMM"])
                baseline = same_type_baseline(
                    base_alpha, base_alpha if name == "botone" else 1 - np.sqrt(1 - base_alpha), f
                )
                closest = min(range(limit + 1), key=lambda i: abs(scores[f, i] - baseline))
                item.update(
                    grid_optimal_alpha=best / 100,
                    grid_objective=scores[f, best],
                    equivalent_alpha=closest / 100,
                    released_equivalent_alpha=float(row["equivalent"]),
                    same_skill_baseline=baseline,
                )
            checks.append(item)
        results[name] = {
            "solves": len(scores),
            "checks": checks,
            "max_abs_published_gap": max(
                abs(r["published"] - r["open_solver_at_released_alpha"]) for r in checks
            ),
        }
    return {
        "author_revision": "e25ddb7b6d77446c98baa4d3eaa88f6787487654",
        "input_sha256_lf": RELEASE_HASHES,
        "horizon": HORIZON,
        "objective": "sum of the four populations in periods 1 to T-1",
        "solver": "scipy.optimize.linprog / HiGHS",
        "results": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("release", type=Path)
    p.add_argument(
        "--full", action="store_true", help="reoptimize every reported fraction and bot rate"
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument(
        "--scratch", type=Path, help="cache completed per-rate results for this author release"
    )
    a = p.parse_args()
    a.output.write_text(
        json.dumps(evaluate(a.release, a.full, a.workers, a.scratch), indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
