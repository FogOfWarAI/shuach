"""TrueSkill Through Time on public historical chess with the original annual clock."""

import argparse
import hashlib
import json
import math
import re
import zipfile
from pathlib import Path

import trueskillthroughtime as ttt


def evaluate(archive):
    with zipfile.ZipFile(archive) as z:
        games = z.read(next(n for n in z.namelist() if n.lower().endswith(".pgn"))).decode("latin1")
    matches = []
    for block in re.split(r"(?=\[Event )", games):
        tags = dict(re.findall(r'^\[(\w+) "([^"]*)"\]', block, re.MULTILINE))
        result = tags.get("Result")
        if result not in {"1-0", "0-1", "1/2-1/2"} or not tags["Date"][:4].isdigit():
            continue
        if not 1850 <= int(tags["Date"][:4]) <= 2006:
            continue
        matches.append(
            (
                int(tags["Date"][:4]),
                [[tags["White"]], [tags["Black"]]],
                {"1-0": [1, 0], "0-1": [0, 1], "1/2-1/2": [0, 0]}[result],
            )
        )
    matches.sort(key=lambda g: g[0])
    years, games, results = map(list, zip(*matches))
    baseline = sum(math.log(0.303 if left == right else (1 - 0.303) / 2) for left, right in results)
    models = []
    for gamma in [0, 60]:
        hist = ttt.History(
            games, results, times=years, mu=1200, sigma=400, beta=480, gamma=gamma, p_draw=0.303
        )
        before = hist.log_evidence()
        hist.convergence(verbose=False)
        after = hist.log_evidence()
        models.append(
            {
                "annual_gamma": gamma,
                "forward_log_evidence": before,
                "smoothed_event_log_evidence": after,
                "per_game_smoothed_log_evidence": after / len(matches),
            }
        )
    return {
        "input": "https://www.pgnmentor.com/players/Morphy.zip",
        "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "games": len(matches),
        "first_last_years": [years[0], years[-1]],
        "draws": sum(left == right for left, right in results),
        "baseline_log_evidence": baseline,
        "models": models,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(json.dumps(evaluate(args.archive), indent=2) + "\n", encoding="utf-8")
