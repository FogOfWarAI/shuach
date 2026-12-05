"""Compare the author C++ WHR and the Shuach WHR on strong KGS games in 2007."""

import argparse
import datetime
import hashlib
import json
import re
import subprocess
import zipfile
from pathlib import Path

import numpy as np
from scipy.special import expit

from gamematch.models.batch_ratings import whole_history


def evaluate(archive, command):
    games = []
    with zipfile.ZipFile(archive) as z:
        for filename in z.namelist():
            if not filename.lower().endswith(".sgf"):
                continue
            root = z.read(filename).decode("latin1").split(";B[", 1)[0]
            fields = dict(re.findall(r"\b(PB|PW|RE|DT|HA)\[([^\]]*)\]", root))
            if not all(k in fields for k in ["PB", "PW", "RE", "DT"]):
                continue
            if (
                not fields["RE"].startswith(("B+", "W+"))
                or fields["PB"] == fields["PW"]
                or int(fields.get("HA", 0)) > 0
            ):
                continue
            date = datetime.date.fromisoformat(fields["DT"][:10])
            games.append(
                (
                    (date - datetime.date(2007, 1, 1)).days,
                    fields["PB"],
                    fields["PW"],
                    int(fields["RE"].startswith("B+")),
                )
            )
    games.sort()
    cutoff = (datetime.date(2007, 11, 1) - datetime.date(2007, 1, 1)).days
    train = [r for r in games if r[0] < cutoff]
    test = [r for r in games if r[0] >= cutoff]
    ids = {p: str(i) for i, p in enumerate(sorted({p for _, a, b, _ in train for p in (a, b)}))}
    input_text = "".join(f"{d} {ids[a]} {ids[b]} {y}\n" for d, a, b, y in train)
    ref_raw = subprocess.run(command, input=input_text, text=True, capture_output=True, check=True)
    ref_by_id = dict(line.split() for line in ref_raw.stdout.splitlines())
    ref = {p: float(ref_by_id[i]) for p, i in ids.items()}
    local = whole_history(train, variance_per_day=60, prior=1)

    def forecast(r):
        ys = np.asarray([y for _, a, b, y in test])
        log_odds = np.asarray([r.get(a, 0.0) - r.get(b, 0.0) for _, a, b, _ in test])
        return {
            "nll": float(np.mean(np.logaddexp(0, log_odds) - ys * log_odds)),
            "brier": float(np.mean((expit(log_odds) - ys) ** 2)),
        }

    deltas = np.asarray([local[p] - ref[p] for p in ids]) * 400 / np.log(10)
    return {
        "data": "https://dl.u-go.net/gamerecords/KGS-2007-19-11644-.zip",
        "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "train": len(train),
        "test": len(test),
        "training_players": len(ids),
        "dates": "January–October train, November–December test",
        "reference": forecast(ref),
        "shuach": forecast(local),
        "neutral": forecast({}),
        "mean_abs_final_difference_elo": float(abs(deltas).mean()),
        "max_abs_final_difference_elo": float(abs(deltas).max()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reference", nargs="+", required=True)
    args = p.parse_args()
    args.output.write_text(
        json.dumps(evaluate(args.archive, args.reference), indent=2) + "\n", encoding="utf-8"
    )
