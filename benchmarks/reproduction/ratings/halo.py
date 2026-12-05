"""Run the original Weng–Lin C reference on Microsoft's public Halo 2 Beta matches."""

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path


def games(path):
    def scores(node):
        children = list(node)
        return [(key.text, int(val.text)) for key, val in zip(children[::2], children[1::2])]

    for _, node in ET.iterparse(path, events=("end",)):
        if node.tag == "TwoPlayerGame":
            teams = [
                ([node.attrib[f"Player{i}"]], int(node.get(f"Player{i}Score", 0))) for i in (1, 2)
            ]
        elif node.tag == "MultiPlayerGame":
            teams = [([key], val) for key, val in scores(node.find("PlayerScores"))]
        elif node.tag == "TeamGame":
            teams = []
            for team in node.findall("Teams/Team"):
                values = scores(team.find("PlayerScores"))
                teams.append(([key for key, _ in values], sum(val for _, val in values)))
        else:
            continue
        yield teams
        node.clear()


def evaluate(program, paths):
    results = {}
    for path in paths:
        fixtures = list(games(path))
        ids = {}
        with tempfile.TemporaryDirectory() as temp:
            data = Path(temp) / "matches.data"
            body = []
            for teams in fixtures:
                body.append(len(teams))
                # The reference reader expects teams sorted by decreasing score.
                for roster, points in sorted(teams, key=lambda t: -t[1]):
                    body.extend([points, len(roster)])
                    body.extend(ids.setdefault(p, len(ids)) for p in roster)
            data.write_text(
                "\n".join(map(str, [len(fixtures), len(ids), *body])) + "\n", encoding="ascii"
            )
            models = {}
            for method, name in enumerate(("BT-full", "BT-partial", "PL", "TM-full", "TM-partial")):
                proc = subprocess.run(
                    [str(program.resolve()), str(method), str(data)],
                    check=True,
                    text=True,
                    capture_output=True,
                )
                correct, total, err = re.search(
                    r"Using mu: correct (\d+)\s+total (\d+) error ([\d.]+)", proc.stdout
                ).groups()
                models[name] = {
                    "correct": int(correct),
                    "evaluated_pairs": int(total),
                    "error": float(err),
                }
        results[path.stem.split("Halo2-")[-1]] = {
            "games": len(fixtures),
            "players": len(ids),
            "models": models,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rank_executable", type=Path)
    p.add_argument("halo_xml", type=Path, nargs="+")
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    args.output.write_text(
        json.dumps(evaluate(args.rank_executable, args.halo_xml), indent=2) + "\n", encoding="utf-8"
    )
