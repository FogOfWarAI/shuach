"""Evaluate complete eligible chronological CHAMP or KEGC cohorts."""

import argparse
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[2] / "predictions"
sys.path.insert(0, str(BASE))
import champ_dawn  # noqa: E402
import kegc_kpl  # noqa: E402

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=("champ", "kegc"))
    p.add_argument("output", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    a = p.parse_args()
    full = (sys.maxsize,) * 3
    if a.method == "champ":
        result = champ_dawn.evaluate(*a.sources, limits=full, variants=("dawn_ned", "dawn_bce"))
    else:
        result = kegc_kpl.evaluate(
            *a.sources, graph=BASE / "hok-graph.json", limits=full, train_graph=True
        )
        result["timeline"] = (
            "Earlier-day player histories; static graph fitted exclusively through 2024. Validate in 2025 and test in 2026."
        )
    a.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
