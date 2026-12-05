# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 GameMatch contributors

"""Test the cross-mode skill factor of TrueSkill2 on two Lichess clocks."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from gamematch.models.trueskill2 import ModeParameters, TrueSkill2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "duels"))
from lichess import load  # noqa: E402


def evaluate(archive):
    clocks = ("180+0", "300+0")
    games = sorted(
        ((g.stamp, g.site, c, g) for c in clocks for g in load(archive, c)[0]), key=lambda r: r[:2]
    )
    results = {}
    for shared in (False, True):
        params = {
            mode: ModeParameters(weight=float(shared), offset_variance=0.5 if shared else 1.0)
            for mode in clocks
        }
        model = TrueSkill2(params, base_variance=0.5)
        loss, brier, count = Counter(), Counter(), Counter()
        for stamp, _, mode, g in games:
            day = int(stamp[8:10])
            if day <= 20:
                model.update(g.teams, g.outcome, mode, day)
            elif day >= 22:
                p = model.predict(g.teams, mode, day)
                loss[mode] -= np.log(max(1e-15, p[g.outcome]))
                brier[mode] += (p[2] + 0.5 * p[1] - g.outcome / 2) ** 2
                count[mode] += 1
        results["shared" if shared else "independent"] = {
            c: {
                "games": count[c],
                "three_way_log_loss": loss[c] / count[c],
                "expected_points_mse": brier[c] / count[c],
            }
            for c in clocks
        }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(evaluate(args.archive), indent=2) + "\n", encoding="utf-8", newline="\n"
    )
