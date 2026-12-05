"""Fifty seeded 80/20 held-match repetitions for Bradley–Terry with the authors' logistic prior."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def map_scores(n, winners, losers):
    def loss(s):
        delta = s[winners] - s[losers]
        objective = (
            np.logaddexp(0, -delta).sum() + np.logaddexp(0, s).sum() + np.logaddexp(0, -s).sum()
        )
        err = expit(-delta)
        return objective, 2 * expit(s) - 1 + np.bincount(losers, err, minlength=n) - np.bincount(
            winners, err, minlength=n
        )

    fit = minimize(
        loss, np.zeros(n), jac=True, method="L-BFGS-B", options={"ftol": 1e-12, "maxiter": 500}
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lists", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    rows = []
    for path in sorted(a.lists.glob("*.txt")):
        raw = [s.split() for s in path.read_text().splitlines() if s.strip()]
        unique, idx = np.unique(raw, return_inverse=True)
        pairs = idx.reshape(-1, 2)
        folds = []
        for seed in range(50):
            order = np.random.default_rng(20261206 + seed).permutation(len(pairs))
            cut = int(0.8 * len(pairs))
            s = map_scores(len(unique), *pairs[order[:cut]].T)
            winner, loser = pairs[order[cut:]].T
            gap = s[winner] - s[loser]
            folds.append(
                [float(np.logaddexp(0, -gap).mean()), float(np.mean((np.sign(gap) + 1) / 2))]
            )
        rows.append(
            {
                "name": path.stem,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "games": len(raw),
                "players": len(unique),
                "test": len(winner),
                "mean_nll": np.mean(folds, axis=0)[0],
                "mean_accuracy": np.mean(folds, axis=0)[1],
                "seed_metrics": folds,
            }
        )
    a.output.write_text(
        json.dumps(
            {
                "neutral_nll": np.log(2),
                "neutral_accuracy": 0.5,
                "seed_base": 20261206,
                "seed_columns": ["nll", "accuracy"],
                "networks": rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )
