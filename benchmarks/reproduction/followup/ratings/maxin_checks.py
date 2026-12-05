"""Check boundary settings of the compiled MaxIn-Elo sweep against direct author runs."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from maxin_grid import run

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout", type=Path)
    p.add_argument("grid", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    data = json.loads(a.grid.read_text())["games"]
    games = sorted(data)
    selected = [
        (0.2, 0.01, 5),
        (2.0, 5.0, 3),
        (0.6, 0.05, 3),
        (1.8, 1.0, 5),
        (1.4, 0.5, 1),
        (0.4, 0.01, 3),
    ]
    jobs = [(a.checkout.resolve(), g, "MaxInELO", *params, 0) for g, params in zip(games, selected)]
    checks = []
    with ProcessPoolExecutor(4) as pool:
        for result in pool.map(run, jobs):
            g = result["game"]
            setting = tuple(result[k] for k in ("alpha", "eta", "delta"))
            comparable = [
                next(row[-2:] for row in data[g][str(seed)] if tuple(row[:3]) == setting)
                for seed in range(1, 6)
            ]
            np.testing.assert_allclose(comparable, result["seed_results"], rtol=1e-10, atol=1e-12)
            checks.append(
                {
                    "game": g,
                    "parameters": setting,
                    "reference": result["seed_results"],
                    "max_abs_difference": float(
                        abs(np.array(comparable) - result["seed_results"]).max()
                    ),
                }
            )
    a.output.write_text(
        json.dumps({"seeds": [1, 2, 3, 4, 5], "checks": checks}, indent=2) + "\n", encoding="utf8"
    )
