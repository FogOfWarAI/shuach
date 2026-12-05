"""Six original transitive matrices, five author methods and five author random seeds."""

import argparse
import contextlib
import hashlib
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression


def logistic(**kwargs):
    kwargs["penalty"] = None
    return LogisticRegression(**kwargs)


def run(task):
    root, game, method, alpha, eta, delta, melo = task
    sys.path.insert(0, str(root / "src"))
    import MaxInELO
    import mELOMLE
    from mDBGD import DBGD
    from mrandom import Rand
    from mRGUCB import RGUCB

    classes = {
        "random": Rand,
        "RGUCB": RGUCB,
        "DBGD": DBGD,
        "MaxInP": mELOMLE.EloSMLE,
        "MaxInELO": MaxInELO.MaxInELO,
    }
    mELOMLE.LogisticRegression = MaxInELO.LogisticRegression = logistic
    time.clock = time.perf_counter
    path = root / "src/games" / (game + ".npy")
    payoff = np.load(path, allow_pickle=False)
    np.fill_diagonal(payoff, 0)
    c = 0.7 if method.startswith("MaxIn") else 0
    tau = int(max(len(payoff), np.log(2000)) * c)
    runs = []
    with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet):
        for seed in range(1, 6):
            np.random.seed(seed)
            random.seed(seed)
            obj = classes[method](len(payoff), 2000, 1, (payoff + 1) / 2, melo)
            _, _, reg, _ = obj.sampling(alpha, eta, tau, 0, delta, save_rate=1)
            runs.append([float(reg[0][-1]), float(reg[1][-1])])
    if not np.isfinite(runs).all():
        raise ValueError((game, method))
    return {
        "game": game,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "method": method,
        "alpha": alpha,
        "eta": eta,
        "delta": delta,
        "tau": tau,
        "seed_results": runs,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--melo", action="store_true", help="run the author's nontransitive game settings"
    )
    p.add_argument(
        "--methods",
        nargs="+",
        default=["random", "RGUCB", "DBGD", "MaxInP", "MaxInELO"],
        choices=["random", "RGUCB", "DBGD", "MaxInP", "MaxInELO"],
    )
    p.add_argument(
        "--games",
        nargs="+",
        default=[
            "Elo game",
            "Transitive game",
            "Triangular game",
            "Elo game + noise=0.1",
            "Elo game + noise=0.05",
            "Elo game + noise=0.01",
        ],
    )
    p.add_argument(
        "--full", action="store_true", help="include the complete original parameter grids"
    )
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    tasks = []
    campaign = (
        ["5,3-Blotto", "Kuhn-poker", "Blotto", "tic_tac_toe", "AlphaStar", "hex(board_size=3)"]
        if a.melo
        else a.games
    )
    for game in campaign:
        for m in a.methods:
            alphas = (
                [v / 5 for v in range(1, 11)]
                if a.full and m.startswith("MaxIn")
                else [int(m.startswith("MaxIn"))]
            )
            etas = [0] if m == "MaxInP" else ([0.01, 0.05, 0.1, 0.5, 1, 5] if a.full else [0.1])
            deltas = (
                ([1, 3, 5] if a.full else [1]) if m == "MaxInELO" else [0.2 if m == "RGUCB" else 0]
            )
            tasks.extend(
                (a.checkout.resolve(), game, m, alpha, eta, delta, int(a.melo))
                for alpha in alphas
                for eta in etas
                for delta in deltas
            )
    rows = []
    with ProcessPoolExecutor(a.workers) as pool:
        for f in as_completed([pool.submit(run, t) for t in tasks]):
            rows.append(f.result())
            rows.sort(key=lambda r: (r["game"], r["method"], r["alpha"], r["eta"], r["delta"]))
            a.output.write_text(
                json.dumps(
                    {
                        "rounds": 2000,
                        "seeds": [1, 2, 3, 4, 5],
                        "columns": ["final_reciprocal_rank", "final_regret"],
                        "rows": rows,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf8",
            )
