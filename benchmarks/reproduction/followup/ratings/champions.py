"""Annual TTT states, draw baseline and drift ablation for historical champion archives."""

import argparse
import hashlib
import json
import math
import re
import zipfile
from collections import Counter
from pathlib import Path

import trueskillthroughtime as ttt


def read(archives):
    unique = {}
    hashes = {}
    for path in archives:
        hashes[path.stem] = hashlib.sha256(path.read_bytes()).hexdigest()
        with zipfile.ZipFile(path) as z:
            text = z.read(next(n for n in z.namelist() if n.lower().endswith(".pgn"))).decode(
                "latin1"
            )
        for block in re.split(r"(?=\[Event )", text):
            fields = dict(re.findall(r'^\[(\w+) "([^"]*)"\]', block, re.MULTILINE))
            year = fields.get("Date", "")[:4]
            if not year.isdigit() or not 1850 <= int(year) <= 2006:
                continue
            result = fields.get("Result")
            if result not in ("1-0", "0-1", "1/2-1/2"):
                continue
            moves = re.sub(r"^\[.*?\]\s*$", "", block, flags=re.MULTILINE)
            moves = " ".join(re.sub(r"\{[^}]*\}", "", moves).split())
            key = (fields["Date"], fields["White"], fields["Black"], result, moves)
            unique[key] = (
                int(year),
                [[fields["White"]], [fields["Black"]]],
                {"1-0": [1, 0], "0-1": [0, 1], "1/2-1/2": [0, 0]}[result],
            )
    return sorted(unique.values(), key=lambda g: g[0]), hashes


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archives", type=Path, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    matches, hashes = read(a.archives)
    years, games, outcomes = map(list, zip(*matches))
    names = Counter(s[0] for game in games for s in game)
    targets = {
        p.stem: max(
            (n for n in names if n.lower().startswith(p.stem.lower() + ",")),
            key=names.get,
            default=None,
        )
        for p in a.archives
    }
    report = {
        "archives_sha256": hashes,
        "games": len(games),
        "players": len(names),
        "year_range": [min(years), max(years)],
        "archive_key": "date, white, black, result, moves without annotations or whitespace differences",
        "baseline_log_evidence": sum(
            math.log(0.303 if y[0] == y[1] else 0.697 / 2) for y in outcomes
        ),
        "models": [],
    }
    for gamma in (0, 60):
        history = ttt.History(
            games, outcomes, times=years, mu=1200, sigma=400, beta=480, gamma=gamma, p_draw=0.303
        )
        forward = history.log_evidence()
        history.convergence(verbose=False)
        curves = history.learning_curves()
        champions = {}
        for archive, name in targets.items():
            if name:
                curve = curves[name]
                when, dist = max(curve, key=lambda x: x[1].mu)
                champions[archive] = {
                    "games": names[name],
                    "peak_year": int(when),
                    "peak_mean": dist.mu,
                    "peak_sd": dist.sigma,
                }
        report["models"].append(
            {
                "annual_gamma": gamma,
                "forward_log_evidence": forward,
                "smoothed_event_log_evidence": history.log_evidence(),
                "champions": champions,
            }
        )
        a.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
