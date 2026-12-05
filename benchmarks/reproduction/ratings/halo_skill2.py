"""Transfer the published Halo 5 scale to Microsoft's dated Halo 2 Slayer release."""

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import numpy as np

from gamematch.models.trueskill2 import ModeParameters, TrueSkill2


def evaluate(path):
    matches = []
    for _, node in ET.iterparse(path, events=["end"]):
        if node.tag != "TeamGame":
            continue
        if node.get("Variant") == "Slayer":
            groups = []
            scores = []
            for team in node.findall("Teams/Team"):
                records = list(team.find("PlayerScores"))
                groups.append([v.text for v in records[::2]])
                scores.append(sum(int(v.text) for v in records[1::2]))
            when = datetime.strptime(node.attrib["EndTime"], "%m/%d/%Y %H:%M:%S")
            matches.append(
                (when, node.attrib["Id"], groups, int(np.sign(scores[0] - scores[1])) + 1)
            )
        node.clear()
    matches.sort()
    start = matches[0][0]
    cut = int(len(matches) * 0.8)
    div = matches[cut][0]
    config = ModeParameters(
        offset_mean=3, offset_variance=1e-8, performance_variance=1, draw_margin=0.001
    )
    model = TrueSkill2(
        {"slayer": config}, base_variance=1.6 - 1e-8, match_drift=1e-6, time_drift=1e-16
    )
    scores = {"paper_scale": [], "training_outcome_frequencies": []}
    freq = np.ones(3)
    for when, _, teams, outcome in matches:
        time = (when - start).total_seconds() / 60
        pred = model.predict(teams, "slayer", time)
        if when < div:
            freq[outcome] += 1
        else:
            for key, p in [
                ("paper_scale", pred),
                ("training_outcome_frequencies", freq / freq.sum()),
            ]:
                scores[key].append(
                    (int(p.argmax() == outcome), -np.log(np.clip(p[outcome], 1e-15, 1)))
                )
        model.update(teams, outcome, "slayer", time)
    return {
        "variant": "Slayer",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "train": sum(row[0] < div for row in matches),
        "prequential_test": len(scores["paper_scale"]),
        "training_end_exclusive": div.isoformat(),
        "performance_channels": "team win/draw/loss and roster only",
        "params": {"m0": 3, "v0": 1.6, "beta": 1, "epsilon": 0.001, "gamma": 0.001, "tau": 1e-8},
        "results": {
            k: dict(zip(["accuracy", "nll"], np.mean(v, axis=0))) for k, v in scores.items()
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("small_team_xml", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(
        json.dumps(evaluate(args.small_team_xml), indent=2) + "\n", encoding="utf-8"
    )
