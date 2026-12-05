"""H-ZGL on the authors' Halo2 Small Teams setting, Figure 4 (10 repeated splits)."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from halo import games
from threadpoolctl import threadpool_limits

from gamematch.models.batch_ratings import hypernode_skills


def evaluate(path):
    fixtures = []
    for teams in games(path):
        if len(teams) != 2:
            raise ValueError("expected two teams")
        (a, sa), (b, sb) = teams
        fixtures.append((tuple(a), tuple(b), int(np.sign(sa - sb))))
    y = np.array([x[2] for x in fixtures])
    rows = []
    with threadpool_limits(limits=1):
        for percentage in range(10, 100, 10):
            errors = []
            for repeat in range(10):
                order = np.random.default_rng(20261206 + percentage * 10 + repeat).permutation(
                    len(y)
                )
                cut = len(y) * percentage // 100
                fit = hypernode_skills(
                    (fixtures[i] for i in order[:cut]), regularization=16, allow_unequal=True
                )
                mean = np.mean(list(fit.values()))
                held = order[cut:]
                forecast = np.array(
                    [
                        sum(fit.get(p, mean) for p in fixtures[i][0])
                        - sum(fit.get(p, mean) for p in fixtures[i][1])
                        for i in held
                    ]
                )
                errors.append(float(np.mean((1 - np.sign(forecast) * y[held]) / 2)))
            rows.append(
                {
                    "train_percent": percentage,
                    "mean_pair_error": float(np.mean(errors)),
                    "random_guess_error": 0.5,
                    "replicate_errors": errors,
                }
            )
    return {
        "matches": len(y),
        "players": len(set(p for a, b, _ in fixtures for p in (*a, *b))),
        "draw_fraction": float(np.mean(y == 0)),
        "mu_over_n": 16,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "results": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("small_team", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(json.dumps(evaluate(args.small_team), indent=2) + "\n", encoding="utf-8")
