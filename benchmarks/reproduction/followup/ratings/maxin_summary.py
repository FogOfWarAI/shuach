"""Summarize final reciprocal rank and regret across complete transitive tuning grids."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("main", type=Path)
    p.add_argument("baselines", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    grouped = defaultdict(dict)
    main = json.loads(a.main.read_text())["games"]
    for game, seeds in main.items():
        if set(seeds) != {str(n) for n in range(1, 6)}:
            raise ValueError("incomplete seeds")
        settings = defaultdict(list)
        for rows in seeds.values():
            if len(rows) != 180:
                raise ValueError("incomplete main grid")
            for alpha, eta, delta, rr, reg in rows:
                settings[alpha, eta, delta].append([rr, reg])
        grouped[game]["MaxInELO"] = settings
    for r in json.loads(a.baselines.read_text())["rows"]:
        setting = tuple(r[k] for k in ("alpha", "eta", "delta"))
        grouped[r["game"]].setdefault(r["method"], {})[setting] = r["seed_results"]
    grids = {"random": 6, "RGUCB": 6, "DBGD": 6, "MaxInP": 10, "MaxInELO": 180}
    result = {}
    if len(grouped) != 6:
        raise ValueError("incomplete games")
    for game, methods in grouped.items():
        result[game] = {}
        if set(methods) != set(grids):
            raise ValueError("incomplete methods")
        for method, settings in methods.items():
            if len(settings) != grids[method] or any(len(r) != 5 for r in settings.values()):
                raise ValueError("incomplete baseline grid")
            metrics = [
                (setting, *np.mean(values, axis=0)) for setting, values in sorted(settings.items())
            ]

            def describe(row):
                theta, rr, reg = row
                return {
                    "alpha": theta[0],
                    "eta": theta[1],
                    "delta": theta[2],
                    "mean_final_reciprocal_rank": rr,
                    "mean_final_regret": reg,
                }

            result[game][method] = {
                "configurations": len(settings),
                "best_mean_reciprocal_rank": describe(max(metrics, key=lambda r: r[1])),
                "least_mean_regret": describe(min(metrics, key=lambda r: r[2])),
            }
    a.output.write_text(
        json.dumps(
            {
                "games": result,
                "configurations": 6 * sum(grids.values()),
                "seeds_per_setting": 5,
                "rounds": 2000,
            },
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )
