"""Recompute Table 4's chess policies on the author's 13-rank initial population."""

import argparse
import hashlib
import json
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

POPULATION_SHA256 = "59b18a18df4b056d5737ad9b0b2215c5d1887ba2e993119b728c37b76bcf25c3"
AUTHOR_SCRIPT_SHA256 = "8d13c086a2a951cac07adca4d99065fe45681de51f22099d651700d685365c80"
WIN_BY_RANK_GAP = np.array(
    [
        0.5,
        0.5962263,
        0.6900235,
        0.7757441,
        0.8436018,
        0.8934602,
        0.9239709,
        0.9358586,
        0.9478876,
        1,
        1,
        1,
        1,
    ]
)
LEAVING = [
    [0.01324495, 0.01621103, 0.02538863],
    [0.01324495, 0.01621103, 0.02005528, 0.02901536],
    [0.01324495, 0.01621103, 0.02005528, 0.02292488, 0.03269286],
    [0.01324495, 0.01621103, 0.02005528, 0.02292488, 0.02623096, 0.03616583],
]
HORIZON = 1000
COVERAGE = (
    "Four source losing-streak models. Upper bounds are certified by independently "
    "verifying the full-horizon dual inequalities using exact decimal products. "
    "HiGHS IPM separately solves the complete primal where status is optimal. "
    "Raw shadow-heuristic gains and the author's min(dual,optimal) clipping are reported "
    "separately for converged models. Degenerate myopic LPs can select different "
    "optimal flows under different solvers."
)


def dynamics(m, leaving):
    n = 13 * m
    left, right = np.triu_indices(n)
    pairs = np.arange(len(left))
    flow = np.zeros((n, len(pairs)))
    next_pop = np.zeros_like(flow)
    for own, other, keep in (
        (left, right, np.ones_like(left, dtype=bool)),
        (right, left, left != right),
    ):
        state, opponent, columns = own[keep], other[keep], pairs[keep]
        rank, streak = np.divmod(state, m)
        gap = rank - opponent // m
        win = WIN_BY_RANK_GAP[abs(gap)]
        win = np.where(gap >= 0, win, 1 - win)
        flow[state, columns] = 1.0
        # An unordered off-diagonal flow contributes to both endpoint populations;
        # the author's diagonal variable is mass of individuals rather than number of pairs.
        np.add.at(next_pop, (rank * m, columns), win * (1 - leaving[0]))
        np.add.at(
            next_pop,
            (rank * m + np.minimum(streak + 1, m - 1), columns),
            (1 - win) * (1 - leaving[1:][streak]),
        )
    return sparse.csr_matrix(flow), sparse.csr_matrix(next_pop), left, right


def baseline(initial, transform, left, right, m):
    # SBMM P^1+...+P^(T-1) is also the source's shadow vector for dual control.
    same_rank = np.zeros((m, m))
    for state in range(m):
        column = np.flatnonzero((left == state) & (right == state))[0]
        same_rank[state] = transform[:m, column].toarray().ravel()
    alive = np.ones(m)
    shadow = np.zeros(m)
    for _ in range(1, HORIZON):
        alive = same_rank @ alive
        shadow += alive
    sbmm = float((initial.reshape(13, m) * shadow).sum())
    s = initial.copy()
    total = 0.0
    for _ in range(HORIZON):
        # Random partner is drawn with probability proportional to the population.
        s = transform @ (s[left] * s[right] / s.sum())
        total += s.sum()
    return sbmm, shadow, total


def controlled(initial, flow, transition, shadow, kind):
    n = initial.size
    m = len(shadow)
    rank = np.arange(n) // m
    ones = np.ones(n)
    survival = transition.T @ ones
    fixed_rank_score = transition.T @ (rank if kind == "myopic_high" else 12 - rank)
    s = initial.copy()
    total = 0.0
    max_error = 0.0
    # The source constrains both next-period states and flows to 5,000.
    # Flow variables are bounded by their endpoints, which never exceed that cap.
    max_next = sparse.vstack([transition, -sparse.csr_matrix(survival[None, :])], format="csr")
    options = {"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9}
    for _ in range(HORIZON):
        scale = s.max()
        state = s / scale

        def solve(objective, caps, bounds):
            opt = linprog(
                -objective,
                A_eq=flow,
                b_eq=state,
                A_ub=caps,
                b_ub=bounds,
                bounds=(0, 5000 / scale),
                method="highs-ds",
                options=options,
            )
            if not opt.success:
                raise RuntimeError(opt.message)
            return opt

        if kind == "dual":
            group = s.reshape(13, m).sum(1)
            guess = (
                shadow[-1]
                + (shadow - shadow[-1])[None, :] * (1 - 0.15 * (np.arange(13) - 6))[:, None]
                + np.log(group.sum() / group)[:, None]
            )
            opt = solve(transition.T @ (1 + guess.ravel()), transition, np.full(n, 5000 / scale))
        else:
            primary = solve(survival, transition, np.full(n, 5000 / scale))
            # The same absolute 1e-5 slack is used by the author's second LP.
            opt = solve(
                fixed_rank_score,
                max_next,
                np.r_[np.full(n, 5000 / scale), primary.fun + 1e-5 / scale],
            )
        x = opt.x * scale
        max_error = max(max_error, np.max(abs(flow @ x - s)))
        s = transition @ x
        if s.min() < -1e-7 or s.max() > 5000 + 1e-6:
            raise RuntimeError("Population outside author bounds")
        s = np.maximum(s, 0)
        total += s.sum()
    return {"engagement": float(total), "max_endpoint_balance_residual": float(max_error)}


def full_horizon_primal(initial, flow, progress, m, seconds, barrier_only=False):
    """Solve the complete published horizon after eliminating symmetric duplicates."""
    transitions = HORIZON - 1
    equality = sparse.kron(sparse.eye(transitions), flow, format="csr") - sparse.kron(
        sparse.eye(transitions, k=-1), progress, format="csr"
    )
    rhs = np.zeros((transitions, len(initial)))
    rhs[0] = initial
    survival = np.asarray(progress.sum(axis=0)).ravel()
    # A skill rank cannot gain players. The minimum exit rate also bounds every
    # rank's entire future population, so only the remaining caps need LP rows.
    starting = np.repeat(initial.reshape(13, m).sum(1), m)
    active = (1 - LEAVING[0][0]) ** np.arange(1, HORIZON)[:, None] * starting > 5000
    rows, cols = np.nonzero(active)
    caps = (
        sparse.block_diag([progress[mask] for mask in active], format="csr") if len(rows) else None
    )
    config = {"time_limit": seconds, "ipm_optimality_tolerance": 1e-7}
    if barrier_only:
        # The authors stop their Gurobi barrier at 1e-3 without crossover.
        config.update(run_crossover="off", ipm_optimality_tolerance=1e-3)
    model = linprog(
        -np.tile(survival, transitions),
        A_eq=equality,
        b_eq=rhs.ravel(),
        A_ub=caps,
        b_ub=np.full(len(cols), 5000) if len(cols) else None,
        bounds=(0, 5000),
        method="highs-ipm",
        options=config,
    )
    out = {
        "solver": "HiGHS IPM",
        "seconds_limit": seconds,
        "status": model.status,
        "message": model.message,
        "variables": equality.shape[1],
        "balance_rows": equality.shape[0],
        "nonredundant_candidate_cap_rows": len(cols),
        "barrier_tolerance": config["ipm_optimality_tolerance"],
        "crossover": not barrier_only,
    }
    if model.success:
        out["optimum"] = float(-model.fun)
        out["max_balance_residual"] = float(np.max(abs(equality @ model.x - rhs.ravel())))
    return out


def dual_certificate(initial, flow, progress):
    """Piecewise-linear prices, constrained at every period of the full original LP."""
    knots = np.array([0, 2, 5, 10, 18, 30, 50, 80, 125, 190, 280, 410, 580, 760, 900, HORIZON - 1])
    n = len(initial)
    reward = np.asarray(progress.sum(axis=0)).ravel()
    blocks = []
    for i, (start, end) in enumerate(zip(knots, knots[1:])):
        for t in sorted({start, end - 1}):
            a, b = (t - start) / (end - start), (t + 1 - start) / (end - start)
            p = (1 - a) * flow.T - (1 - b) * progress.T
            q = a * flow.T - b * progress.T
            blocks.append(
                sparse.hstack(
                    [
                        sparse.csr_matrix((len(reward), i * n)),
                        p,
                        q,
                        sparse.csr_matrix((len(reward), (len(knots) - 2 - i) * n)),
                    ]
                )
            )
    # Last price is exactly zero, as no action follows period T-1. With v fixed,
    # A'v[t] - B'v[t+1] >= B'1 for every flow certifies initial'v[0] >= OPT.
    coeff = sparse.vstack(blocks, format="csr")[:, :-n]
    objective = np.r_[initial, np.zeros((len(knots) - 2) * n)]
    model = linprog(
        objective,
        A_ub=-coeff,
        b_ub=-np.tile(reward, len(blocks)),
        bounds=(None, None),
        method="highs-ipm",
    )
    if not model.success:
        raise RuntimeError(model.message)
    prices = np.vstack([model.x.reshape(-1, n), np.zeros(n)])

    def violation(p):
        worst = 0.0
        for i, (start, end) in enumerate(zip(knots, knots[1:])):
            for t in range(start, end):
                v = p[i] + (p[i + 1] - p[i]) * ((t - start) / (end - start))
                following = p[i] + (p[i + 1] - p[i]) * ((t + 1 - start) / (end - start))
                worst = max(worst, float(np.max(reward + progress.T @ following - flow.T @ v)))
        return worst

    worst = violation(prices)
    # Shift all prices uniformly, including terminal price: a nonnegative
    # terminal value is a valid upper bound on the zero remaining reward.
    # Each endpoint leaves with at least 0.01324495, hence this adjustment
    # repairs every inequality by at least the largest measured deficit.
    prices += (worst + 1e-8) / LEAVING[0][0]
    if violation(prices) > 0:
        raise RuntimeError("Nonfeasible full-horizon dual prices")
    return {
        "upper_bound": float(initial @ prices[0]),
        "periods_verified": HORIZON - 1,
        "inequalities_verified": int((HORIZON - 1) * len(reward)),
        "pre_repair_max_deficit": worst,
        "post_repair_max_deficit": 0.0,
        "knots": knots.tolist(),
        "prices_by_rank_and_streak": prices.tolist(),
    }


def certify_decimal(initial, result):
    """Check every original pair inequality exactly at each affine segment endpoint."""
    with localcontext() as context:
        context.prec = 80

        def dec(value):
            return Decimal(str(value))

        prices = [[dec(v) for v in row] for row in result["prices_by_rank_and_streak"]]
        knots = result["knots"]
        m = len(initial) // 13
        leaving = [dec(x) for x in LEAVING[m - 2]]
        pwin = [dec(x) for x in WIN_BY_RANK_GAP]
        if min(prices[-1]) < 0:
            raise ValueError("A negative terminal price invalidates the upper bound")
        pairs = []
        for a in range(len(initial)):
            for b in range(a, len(initial)):
                terms = []
                for own, opposing in [(a, b)] if a == b else [(a, b), (b, a)]:
                    rank, streak = divmod(own, m)
                    gap = rank - opposing // m
                    p = pwin[abs(gap)] if gap >= 0 else 1 - pwin[abs(gap)]
                    terms.append(
                        (
                            own,
                            rank * m,
                            rank * m + min(streak + 1, m - 1),
                            p * (1 - leaving[0]),
                            (1 - p) * (1 - leaving[streak + 1]),
                        )
                    )
                pairs.append(terms)
        minimum = Decimal("Infinity")
        for seg, (start, end) in enumerate(zip(knots, knots[1:])):
            width = end - start
            for t in sorted({start, end - 1}):
                j = t - start
                # Multiply through by the knot width: price, transition and all
                # arithmetic below now use only terminating decimal rationals.
                v = [(width - j) * a + j * b for a, b in zip(prices[seg], prices[seg + 1])]
                next_reward = [
                    (width - j - 1) * a + (j + 1) * b + width
                    for a, b in zip(prices[seg], prices[seg + 1])
                ]
                for terms in pairs:
                    slack = sum(
                        v[own] - win * next_reward[a] - loss * next_reward[b]
                        for own, a, b, win, loss in terms
                    )
                    if slack < 0:
                        raise RuntimeError("Invalid original full-horizon inequality")
                    minimum = min(minimum, slack)
        result["certified_upper_bound_decimal"] = str(
            sum(int(s) * v for s, v in zip(initial, prices[0]))
        )
        result["minimum_width_scaled_endpoint_slack_decimal"] = str(minimum)
        result["verification"] = (
            "Every original symmetric pair at both ends of every linear price segment has nonnegative exact decimal slack after multiplying by the segment width. Slack is affine between endpoints. Nonnegative terminal prices and weak duality give a bound for the complete original 999 transitions, including the population-capped problem."
        )


def run_streak(parameters):
    limit, base, full_seconds, barrier_only = parameters
    m = limit + 1
    initial = base[:, :m].copy()
    initial[:, -1] = base[:, limit:].sum(axis=1)
    initial = initial.ravel()
    leaving = np.array(LEAVING[limit - 1])
    flow, progress, left, right = dynamics(m, leaving)
    sbmm, shadow, random = baseline(initial, progress, left, right, m)
    metrics = {"sbmm": {"engagement": sbmm}, "random": {"engagement": random}}
    for policy in ("dual", "myopic_low", "myopic_high"):
        metrics[policy] = controlled(initial, flow, progress, shadow, policy)
    for result in metrics.values():
        result["relative_gain"] = result["engagement"] / sbmm - 1
    result = {
        "paper_streak_limit": limit,
        "states_per_rank": m,
        "leaving_rates": leaving.tolist(),
        "initial_players": int(initial.sum()),
        "unordered_flow_variables": len(left),
        "policies": metrics,
    }
    certificate = dual_certificate(initial, flow, progress)
    certify_decimal(initial, certificate)
    result["full_horizon_dual_certificate"] = certificate
    if full_seconds:
        primal = full_horizon_primal(initial, flow, progress, m, full_seconds, barrier_only)
        attach_primal(result, primal)
    return result


def attach_primal(row, primal):
    if primal["status"] == 0:
        primal["relative_gain"] = primal["optimum"] / row["policies"]["sbmm"]["engagement"] - 1
        if primal["optimum"] > row["full_horizon_dual_certificate"]["upper_bound"] + 1e-6:
            raise ValueError("Primal solution exceeds certified upper bound")
        row["author_printed_dual_gain"] = min(
            primal["relative_gain"], row["policies"]["dual"]["relative_gain"]
        )
    row["full_horizon_primal_lp"] = primal


def verify_author_baselines(release, rows):
    author = (release / "Table_4.py").read_bytes()
    if hashlib.sha256(author).hexdigest() != AUTHOR_SCRIPT_SHA256:
        raise ValueError("Unexpected author source")
    # Execute the author's own initialization and policy blocks in the released
    # data directory. The Gurobi blocks between them implement other policies.
    program = [
        "import json, pandas as pd, numpy as np",
        "K=13; part=1; gamma=1; T=1000",
        "answers=[]",
    ]
    for block in re.split(
        r"^### results for m=\d+\s*$", author.decode().replace("\r\n", "\n"), flags=re.MULTILINE
    )[1:]:
        program.extend(
            [
                block.split("#Optimal policy")[0],
                block.split("###########SBMM")[1].split("R_opt=")[0],
                block.split("#random match")[1].split("Result_m_")[0],
                "answers.append([float(V_SBMM), float(V_rdm)])",
            ]
        )
    program.append("print(json.dumps(answers))")
    output = subprocess.check_output(
        [sys.executable, "-c", "\n".join(program)], cwd=release, text=True
    )
    references = json.loads(output)
    if len(references) != len(rows):
        raise RuntimeError("Expected all four author model blocks")
    for row, ref in zip(rows, references):
        measured = [row["policies"][policy]["engagement"] for policy in ("sbmm", "random")]
        if not np.allclose(measured, ref, rtol=1e-12, atol=1e-7):
            raise RuntimeError("Independent open implementation disagrees with author baselines")
        row["executed_author_baselines"] = {
            "sbmm": ref[0],
            "random": ref[1],
            "maximum_absolute_difference": float(np.max(abs(np.asarray(measured) - ref))),
        }


def released_population(release):
    population = release / "initialstate_losingstreak.csv"
    for path, digest in (
        (population, POPULATION_SHA256),
        (release / "Table_4.py", AUTHOR_SCRIPT_SHA256),
    ):
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected release of {path.name}")
    return np.loadtxt(population, delimiter=",", skiprows=1, usecols=range(1, 7))


def verify_saved(release, data):
    base = released_population(release)
    rows = data["rows"]
    if [r["paper_streak_limit"] for r in rows] != [1, 2, 3, 4]:
        raise ValueError("Expected four ordered loss-streak settings")
    verify_author_baselines(release, rows)
    for k, row in enumerate(rows, 1):
        initial = np.column_stack([base[:, :k], base[:, k:].sum(1)]).ravel()
        certificate = row["full_horizon_dual_certificate"]
        checked = dict(certificate)
        certify_decimal(initial, checked)
        for field in (
            "certified_upper_bound_decimal",
            "minimum_width_scaled_endpoint_slack_decimal",
        ):
            if checked[field] != certificate[field]:
                raise ValueError("Saved full-horizon dual certificate failed recheck")
        primal = row.get("full_horizon_primal_lp", {})
        if primal.get("status") == 0 and primal["optimum"] > float(
            checked["certified_upper_bound_decimal"]
        ):
            raise ValueError("Saved optimum exceeds certified upper bound")


def evaluate(release, workers, full_seconds, barrier_only=False):
    base = released_population(release)
    parameters = [(limit, base, full_seconds, barrier_only) for limit in range(1, 5)]
    if workers == 1:
        rows = [run_streak(p) for p in parameters]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(run_streak, parameters))
    verify_author_baselines(release, rows)
    return {
        "record": 15,
        "paper": "https://doi.org/10.1287/mnsc.2023.02957",
        "author_implementation": "https://github.com/leixiao32229/Matchmaking/blob/main/Table_4.py",
        "initial_state_sha256": POPULATION_SHA256,
        "author_script_sha256": AUTHOR_SCRIPT_SHA256,
        "horizon": HORIZON,
        "rank_count": 13,
        "rank_gap_win_rate": WIN_BY_RANK_GAP.tolist(),
        "participation": 1,
        "bot_fraction": 0,
        "discount_factor": 1,
        "objective": "As released: SBMM sums periods 1 through 999. Random, dual and myopic simulation sum periods 1 through 1000. Relative gains use the same 999-period SBMM denominator as the author's printout.",
        "solver": "scipy.optimize.linprog/HiGHS dual simplex. Symmetric endpoint flows, same rank-transition and one-step LP constraints. The two-stage myopic solver retains the original 1e-5 absolute objective tolerance.",
        "coverage": COVERAGE,
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("--workers", type=int, default=1, choices=range(1, 5))
    parser.add_argument(
        "--full-seconds",
        type=int,
        default=420,
        help="HiGHS time limit per complete primal model (zero skips it)",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--barrier-only",
        action="store_true",
        help="Use the author's 1e-3 barrier tolerance and omit crossover.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Recheck the saved decimal certificates and execute both author baselines without fitting any LP.",
    )
    args = parser.parse_args()
    if args.verify_only:
        verify_saved(args.release, json.loads(args.output.read_text(encoding="utf-8")))
        print("Verified all four full-horizon dual certificates and eight author baselines.")
    else:
        result = evaluate(args.release, args.workers, args.full_seconds, args.barrier_only)
        args.output.write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
