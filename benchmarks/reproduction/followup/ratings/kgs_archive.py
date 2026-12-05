"""Coulom Table 1 chronology and fixed even-game komi on public high-rank KGS SGFs."""

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
import zipfile
from datetime import date
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("archives", type=Path, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    start = date(2000, 11, 7)
    cut = (date(2005, 5, 21) - start).days
    end = date(2007, 10, 1)
    games = []
    hashes = []
    for path in a.archives:
        hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                if not name.lower().endswith(".sgf"):
                    continue
                txt = z.read(name).decode("latin1").split(";B[", 1)[0]
                fields = dict(re.findall(r"\b(PB|PW|RE|DT|HA|KM|RU)\[([^\]]*)\]", txt))
                if not all(k in fields for k in ("PB", "PW", "RE", "DT", "KM")):
                    continue
                stamp = re.match(r"^(\d{4})-(\d{1,2})-(\d{1,2})(?:$|\D)", fields["DT"])
                if not stamp:
                    continue
                when = date(*map(int, stamp.groups()))
                b, w = fields["PB"], fields["PW"]
                if (
                    not start <= when <= end
                    or b == w
                    or int(fields.get("HA", 0))
                    or float(fields["KM"]) != 6.5
                ):
                    continue
                if fields["RE"].startswith(("B+", "W+")):
                    games.append(((when - start).days, b, w, int(fields["RE"].startswith("B+"))))
    games.sort()
    ids = {p: i for i, p in enumerate(sorted({p for _, b, w, _ in games for p in [b, w]}))}
    body = str(cut) + "\n" + "".join(f"{t} {ids[b]} {ids[w]} {y}\n" for t, b, w, y in games)
    from io import StringIO

    with tempfile.TemporaryDirectory() as temp, zipfile.ZipFile(a.source) as z:
        root = Path(temp)
        for member in z.namelist():
            if "/src/" in member and not member.endswith("/"):
                (root / Path(member).name).write_bytes(z.read(member))
        exe = root / "ratings"
        subprocess.run(
            [
                "g++",
                "-std=c++11",
                "-O2",
                "-I",
                str(root),
                str(Path(__file__).with_name("kgs_online.cpp")),
                *[
                    str(root / (name + ".cpp"))
                    for name in (
                        "CElo",
                        "CIncrementalWHR",
                        "CWHR",
                        "CGameCollection",
                        "clktimer",
                        "chtime",
                        "userflag",
                    )
                ],
                "-o",
                str(exe),
            ],
            check=True,
        )
        result = subprocess.run([str(exe)], input=body, text=True, capture_output=True, check=True)
        vals = np.loadtxt(StringIO(result.stdout))
    if len(vals) != len(games):
        raise ValueError("missing predictions")
    scores = {}
    for part, mask in (("train", vals[:, 0] == 0), ("test", vals[:, 0] == 1)):
        arr = vals[mask]
        truth = arr[:, 1]
        row = {"games": len(arr)}
        for j, name in ((2, "WHR"), (3, "Elo")):
            p = arr[:, j]
            row[name] = {
                "accuracy": np.mean(np.where(p == 0.5, 0.5, (p > 0.5) == truth)),
                "brier": np.mean((p - truth) ** 2),
            }
        scores[part] = row
    a.output.write_text(
        json.dumps(
            {
                "source_sha256": hashlib.sha256(a.source.read_bytes()).hexdigest(),
                "archive_sha256": hashes,
                "date_bounds": ["2000-11-07", "2005-05-21", "2007-10-01"],
                "players": len(ids),
                "first_last_day_offset": [games[0][0], games[-1][0]],
                "test_published_accuracy": {"WHR": 0.55793, "Elo": 0.55121},
                "metrics": scores,
            },
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )
