"""Measure cross-mode skill transfer versus training an independent copy for each Halo 2 variant."""

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from gamematch.models.trueskill2 import ModeParameters, TrueSkill2


def read(path):
    rows = []
    for _, node in ET.iterparse(path, events=("end",)):
        if node.tag != "TeamGame":
            continue
        teams = []
        scores = []
        for t in node.findall("Teams/Team"):
            records = list(t.find("PlayerScores"))
            teams.append([x.text for x in records[::2]])
            scores.append(sum(int(x.text) for x in records[1::2]))
        if len(teams) == 2:
            rows.append(
                (
                    datetime.strptime(node.attrib["EndTime"], "%m/%d/%Y %H:%M:%S"),
                    node.attrib["Id"],
                    node.attrib["Variant"],
                    teams,
                    int(np.sign(scores[0] - scores[1])) + 1,
                )
            )
        node.clear()
    return sorted(rows)


def run(path):
    matches = read(path)
    variants = sorted({r[2] for r in matches})
    params = {
        v: ModeParameters(
            offset_mean=3, offset_variance=0.16, performance_variance=1, draw_margin=0.001
        )
        for v in variants
    }

    def model(p):
        return TrueSkill2(p, base_variance=1.44, match_drift=1e-6, time_drift=1e-16)

    pooled = model(params)
    independent = {v: model({v: params[v]}) for v in variants}
    train = Counter()
    accum = defaultdict(lambda: defaultdict(list))
    cut = matches[int(0.8 * len(matches))][0]
    freq = {v: np.ones(3) for v in variants}
    for when, _, variant, teams, y in matches:
        minutes = (when - matches[0][0]).total_seconds() / 60
        preds = {
            "shared": pooled.predict(teams, variant, minutes),
            "independent": independent[variant].predict(teams, variant, minutes),
            "training_frequency": freq[variant] / freq[variant].sum(),
        }
        if when >= cut:
            for name, prob in preds.items():
                accum[variant][name].append([int(prob.argmax() == y), -np.log(max(prob[y], 1e-15))])
        else:
            train[variant] += 1
            freq[variant][y] += 1
        pooled.update(teams, y, variant, minutes)
        independent[variant].update(teams, y, variant, minutes)
    return {
        "hash": hashlib.sha256(path.read_bytes()).hexdigest(),
        "matches": len(matches),
        "test_start": cut.isoformat(),
        "rows": [
            {
                "variant": v,
                "train": train[v],
                "test": len(vals["shared"]),
                "scores": {
                    k: dict(zip(("accuracy", "nll"), np.mean(a, axis=0))) for k, a in vals.items()
                },
            }
            for v, vals in sorted(accum.items())
        ],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("modes", type=Path, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.write_text(
        json.dumps({p.stem.split("Halo2-")[-1]: run(p) for p in a.modes}, indent=2) + "\n",
        encoding="utf8",
    )
