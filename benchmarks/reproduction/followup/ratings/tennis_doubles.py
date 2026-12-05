"""Re-run all four Ricatte prediction curves on historical ATP Tour doubles, January 2009–September 2011."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from halo_controls import evaluate_controls
from threadpoolctl import threadpool_limits

from gamematch.models.batch_ratings import hypernode_skills
from gamematch.models.hypernode_svr import hypernode_svr_skills


def fixtures(paths):
    included = []
    rejected = Counter()
    levels = Counter()
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as src:
            for row in csv.DictReader(src):
                if not "20090101" <= row["tourney_date"] <= "20110930":
                    continue
                teams = [tuple(row[k + i + "_id"] for i in ("1", "2")) for k in ("winner", "loser")]
                if any(not p for team in teams for p in team) or len(set(teams[0] + teams[1])) != 4:
                    rejected["missing or duplicate player"] += 1
                    continue
                sets = []
                tokens = row["score"].split()
                for i, token in enumerate(tokens):
                    score = re.fullmatch(r"\[?(\d+)-(\d+)(?:\(\d+\))?\]?", token)
                    if not score or score[1] == score[2]:
                        break
                    x, y = int(score[1]), int(score[2])
                    high, low = max(x, y), min(x, y)
                    match_tiebreak = (
                        row["tourney_name"] != "Wimbledon"
                        and i == 2
                        and i == len(tokens) - 1
                        and sum(sets) == 0
                        and (high, low) == (1, 0)
                    )
                    if not (
                        high >= 6 and (high - low >= 2 or (high, low) == (7, 6)) or match_tiebreak
                    ):
                        break
                    sets.append(1 if x > y else -1)
                else:
                    # Some Wimbledon 3–0 wins are recorded with best_of=3.
                    wins = sets.count(1)
                    if (
                        sets
                        and sets[-1] == 1
                        and wins in (2, 3)
                        and wins >= (int(row["best_of"]) + 1) // 2
                        and sum(sets) > 0
                    ):
                        included.append((*teams, sum(sets)))
                        levels[row["tourney_level"]] += 1
                        continue
                rejected["incomplete or undecodable score"] += 1
    return included, dict(rejected), dict(levels)


def split(task):
    data, wheel, pct = task
    # The two rating baselines use win/loss, while hypernode models see set margin.
    controls = evaluate_controls([(a, b, 1) for a, b, _ in data], wheel, pct)
    methods = {"H-ZGL": hypernode_skills, "H-SVR": hypernode_svr_skills}
    runs = controls["errors"]
    with threadpool_limits(1):
        for rep in range(10):
            order = np.random.default_rng(20261206 + pct * 10 + rep).permutation(len(data))
            n = len(data) * pct // 100
            for name, model in methods.items():
                rating = model((data[i] for i in order[:n]), regularization=16)
                default = np.mean(list(rating.values()))
                wrong = []
                for i in order[n:]:
                    winner, loser, _ = data[i]
                    diff = sum(rating.get(p, default) for p in winner) - sum(
                        rating.get(p, default) for p in loser
                    )
                    wrong.append((1 - np.sign(diff)) / 2)
                runs[rep][name] = np.mean(wrong)
    return {
        "train_percent": pct,
        "runs": runs,
        "mean_error": {k: np.mean([r[k] for r in runs]) for k in runs[0]},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seasons", type=Path, nargs=3)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data, rejected, levels = fixtures(args.seasons)
    if not data:
        raise ValueError("no eligible doubles matches in the requested seasons")
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(split, [(data, args.wheel, p) for p in range(10, 100, 10)]))
    report = {
        "source": "https://github.com/azhou5849/tennis-atp-sackmann-data",
        "season_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in args.seasons},
        "wheel_sha256": hashlib.sha256(args.wheel.read_bytes()).hexdigest(),
        "period": ["2009-01-01", "2011-09-30"],
        "date_basis": "tournament start",
        "levels": levels,
        "excluded": rejected,
        "games": len(data),
        "players": len({p for a, b, _ in data for p in a + b}),
        "margin_counts": dict(Counter(y for _, _, y in data)),
        "results": rows,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
