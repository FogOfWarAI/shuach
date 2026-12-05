"""Replay the Table 8 heuristic arms and audit every published balance label."""

import argparse
import hashlib
import json
import re
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

PAPER = {
    6: [5879.5, 1599.8, 1279.2, 1578.5, 1279.2],
    18: [17348.0, 1529.3, 1131.9, 1531.2, 1949.0],
    20: [None, 17630.6, 1901.3, 16520.2, 1769.7],
    60: [None, 16749.0, 1841.9, 51287.9, 5242.3],
}


def objective(teams):
    return np.abs(teams[:, 0].sum(axis=1) - teams[:, 1].sum(axis=1))


def run(release):
    code = release.resolve() / "code"
    sys.path.insert(0, str(code))
    from script.strategy import division_heuristic, optmatch

    previous = Path(__file__).resolve().parents[2] / "allocation/enmatch.json"
    hashes = json.loads(previous.read_text())["results"]
    out = {}
    for file in sorted((code / "dataset").glob("*.csv")):
        sha = hashlib.sha256(file.read_bytes()).hexdigest()
        if hashes[file.name]["sha256"] != sha:
            raise ValueError(f"input differs from pinned release: {file.name}")
        n, k = map(int, file.name.split("_")[1:3])
        groups = n // (2 * k)
        methods = ["random", "tier_100", "tier_1000", "optmatch_100", "optmatch_1000"]
        totals = np.zeros(len(methods))
        returned_cost_error = 0
        six = np.asarray([[0, *other] for other in combinations(range(1, 6), 2)])
        optima = labels_consistent = meets_parity = labeled_cost = 0
        with file.open() as stream:
            for i, line in enumerate(stream):
                pool, teams, label = line.rstrip().split("@")
                players = np.fromstring(pool, sep=",", dtype=np.int64)
                assignment = np.fromiter(
                    map(int, re.findall(r"\d+", teams)), dtype=np.int64
                ).reshape(groups, 2, k)
                if not np.array_equal(np.sort(players), np.sort(assignment.ravel())):
                    raise ValueError(f"invalid released partition of {file.name} row {i}")
                score = int(objective(assignment).sum())
                labeled_cost += score
                labels_consistent += score == float(label)
                meets_parity += score == players.sum() % 2
                if n == 6:
                    optima += score == np.min(np.abs(2 * players[six].sum(axis=1) - players.sum()))
                if i >= 1000:
                    continue
                np.random.seed(590000 + i)
                totals[0] += objective(np.random.permutation(players).reshape(groups, 2, k)).sum()
                for j, algorithm in enumerate((division_heuristic, optmatch)):
                    for b, budget in enumerate((10, 100) if k == 3 else (100, 1000)):
                        np.random.seed(590000 + i)
                        result, cost = algorithm.run(
                            players.copy(), k, objective, groups, enumerate_max=budget
                        )
                        if not np.array_equal(np.sort(players), np.sort(result.ravel())):
                            raise ValueError(f"returned allocation is invalid on row {i}")
                        real_cost = objective(result).sum()
                        returned_cost_error += real_cost != np.sum(cost)
                        totals[1 + 2 * j + b] += real_cost
        out[str(n)] = {
            "sha256": sha,
            "pools_audited": i + 1,
            "released_cost_mean": labeled_cost / (i + 1),
            "labels_equal_allocation": int(labels_consistent),
            "global_optima_by_integer_parity_bound": int(meets_parity),
            "global_optima_by_exhaustion": int(optima) if n == 6 else None,
            "paper_table8_means": dict(zip(methods, PAPER[n])),
            "replayed_means_1000_pools": dict(zip(methods, (totals / 1000).tolist())),
            "author_heuristic_reported_vs_recalculated_cost_mismatches": int(returned_cost_error),
        }
        print(f"completed {n} players", flush=True)
    return {
        "author_revision": "347a27d2f02fd12835a514269330e2e548c623b1",
        "appendix": "Table 8",
        "search_budgets": {"3_per_team": [10, 100], "10_per_team": [100, 1000]},
        "evaluation": "first 1000 released pools per file; fresh common seed per pool; random is a uniform permutation",
        "instances": out,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(run(args.release), indent=2, allow_nan=False) + "\n",
        encoding="utf8",
        newline="\n",
    )
