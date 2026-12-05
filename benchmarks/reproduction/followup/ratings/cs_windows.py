"""GElo Table I on the two published CS:GO periods using confirmed five-player rosters."""

import argparse
import hashlib
import json
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from gamematch.models.graph_elo import GraphElo


def fixtures(path):
    with zipfile.ZipFile(path) as z:
        players = pd.read_csv(z.open("players.csv"), usecols=["match_id", "team", "player_id"])
        results = pd.read_csv(
            z.open("results.csv"), usecols=["date", "match_id", "team_1", "team_2", "match_winner"]
        )
    rosters = (
        players.dropna()
        .groupby(["match_id", "team"])
        .player_id.agg(lambda s: tuple(map(str, sorted(set(s)))))
        .to_dict()
    )
    results["winner"] = np.where(results.match_winner == 1, results.team_1, results.team_2)
    consistent = results.groupby("match_id").winner.nunique()
    results = (
        results[results.match_id.isin(consistent[consistent == 1].index)]
        .drop_duplicates("match_id")
        .sort_values(["date", "match_id"])
    )
    months = defaultdict(list)
    rejected = 0
    for r in results.itertuples():
        a, b = rosters.get((r.match_id, r.team_1), ()), rosters.get((r.match_id, r.team_2), ())
        if len(a) != 5 or len(b) != 5 or set(a) & set(b):
            rejected += 1
            continue
        months[r.date[:7]].append((a, b, int(r.match_winner == 1)))
    return months, rejected


def window(job):
    name, start, train, test = job
    out = []
    for seed in range(5):
        model = GraphElo(seed=seed).fit(train)
        scores = {}
        for tag, initial in (("elo", model.base), ("gelo", model.ratings)):
            r = initial.copy()
            default = np.mean(list(r.values()))
            errors = ties = 0
            for a, b, won in test:
                for p in (*a, *b):
                    r.setdefault(p, default)
                left, right = np.mean([r[p] for p in a]), np.mean([r[p] for p in b])
                errors += (left < right and won == 1) or (right < left and won == 0)
                ties += left == right
                for team, opponent, y in ((a, right, won), (b, left, 1 - won)):
                    for p in team:
                        r[p] += model.k * (y - expit(np.log(10) / 400 * (r[p] - opponent)))
            scores[tag] = {"error_rate": errors / len(test), "ties": int(ties)}
        out.append(scores)
    return {
        "series": name,
        "first_month": start,
        "train": len(train),
        "test": len(test),
        "seeds": out,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    months, rejected = fixtures(a.archive)
    jobs = []
    for name, start in (("CS1", "2015-12"), ("CS2", "2019-02")):
        keys = [str(v) for v in pd.period_range(start, periods=13, freq="M")]
        for i in range(10):
            jobs.append(
                (
                    name,
                    keys[i],
                    months[keys[i]] + months[keys[i + 1]],
                    months[keys[i + 2]] + months[keys[i + 3]],
                )
            )
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(window, jobs))
    report = {
        "archive_sha256": hashlib.sha256(a.archive.read_bytes()).hexdigest(),
        "excluded_roster_series_all_years": rejected,
        "windows": rows,
    }
    for name in ("CS1", "CS2"):
        report[name] = {
            tag: np.mean(
                [
                    s[tag]["error_rate"]
                    for row in rows
                    if row["series"] == name
                    for s in row["seeds"]
                ]
            )
            for tag in ("elo", "gelo")
        }
    a.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
