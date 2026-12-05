"""Original Weng–Lin tables 3–5 on Microsoft's public Halo 2 FFA and head-to-head modes."""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ratings"))
from halo import games


def prepare(xml, path):
    ids = {}
    body = []
    n = 0
    for teams in games(xml):
        n += 1
        body.append(len(teams))
        for roster, points in sorted(teams, key=lambda item: -item[1]):
            body.extend([points, len(roster)])
            body.extend(ids.setdefault(name, len(ids)) for name in roster)
    path.write_text("\n".join(map(str, [n, len(ids), *body])) + "\n", encoding="ascii")
    return n, len(ids)


def score(program, method, data):
    process = subprocess.run(
        [str(program), str(method), str(data)], capture_output=True, text=True, check=True
    )
    metrics = {}
    for label, suffix in (("all", ""), ("close", " (hard cases)"), ("novice", " (rare cases)")):
        match = re.search(
            re.escape("Using mu" + suffix) + r": correct (\d+)\s+total (\d+) error ([\d.]+)",
            process.stdout,
        )
        correct, total = int(match[1]), int(match[2])
        metrics[label] = {"correct": correct, "pairs": total, "error": 1 - correct / total}
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source_zip", type=Path)
    p.add_argument("matches", nargs="+", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    results = {}
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(a.source_zip) as z:
        root = Path(tmp)
        programs = {}
        for level in [5, 10, 20, 40]:
            code = (
                z.read("rank-1.03/code/rank.c")
                .decode()
                .replace("#define RARE_CASE 5", f"#define RARE_CASE {level}")
            )
            path = root / f"rank{level}.c"
            path.write_text(code)
            programs[level] = root / f"rank{level}"
            subprocess.run(["g++", "-O3", str(path), "-o", str(programs[level]), "-lm"], check=True)
        alternate = root / "gamma.c"
        alternate.write_bytes(z.read("rank-1.03/code/rank1.c"))
        prog_alt = root / "gamma"
        subprocess.run(["g++", "-O3", str(alternate), "-o", str(prog_alt), "-lm"], check=True)
        for xml in a.matches:
            data = root / "games.data"
            n, k = prepare(xml, data)
            methods = ["BT-full", "BT-partial", "PL", "TM-full", "TM-partial"]
            standard = {name: score(programs[5], i, data) for i, name in enumerate(methods)}
            gamma = {name: score(prog_alt, i, data)["all"] for i, name in enumerate(methods)}
            novice = {str(level): score(programs[level], 0, data)["novice"] for level in programs}
            results[xml.stem.split("Halo2-")[-1]] = {
                "games": n,
                "players": k,
                "sha256": hashlib.sha256(xml.read_bytes()).hexdigest(),
                "table3_gamma_one_over_k": gamma,
                "standard": standard,
                "table5_BT_full": novice,
            }
        a.output.write_text(
            json.dumps(
                {
                    "author_archive_sha256": hashlib.sha256(a.source_zip.read_bytes()).hexdigest(),
                    "modes": results,
                },
                indent=2,
            )
            + "\n"
        )
