# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 GameMatch contributors

"""Compare frozen GElo and its own pre-adjustment Elo on five-minute Lichess games."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from gamematch.models.graph_elo import GraphElo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "duels"))
from lichess import day_interval, load, metrics  # noqa: E402


def evaluate(archive):
    games, _ = load(archive, "300+0")
    train = [g for g in games if g.stamp[:10] < "2013.01.21" and g.outcome != 1]
    test = [g for g in games if g.stamp[:10] >= "2013.01.22" and g.outcome != 1]
    model = GraphElo().fit((a, b, g.outcome // 2) for g in train for a, b in [g.teams])
    y = np.array([g.outcome / 2 for g in test])
    probabilities = {
        name: np.array([model.probability(*g.teams, adjusted=adj) for g in test])
        for name, adj in (("elo", False), ("graph_elo", True))
    }
    return {
        "clock": "300+0",
        "train_decisive_games": len(train),
        "test_decisive_games": len(test),
        "players": len(model.base),
        "activity_cutoff": model.active_cutoff,
        "walks_per_player": model.walks,
        "walk_length": model.length,
        "dimensions": model.dimensions,
        "window": model.window,
        "seed": model.seed,
        "metrics": {name: metrics(y, p) for name, p in probabilities.items()},
        "paired_mse_gelo_minus_elo": day_interval(
            [g.stamp[:10] for g in test],
            (probabilities["graph_elo"] - y) ** 2 - (probabilities["elo"] - y) ** 2,
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(evaluate(args.archive), indent=2) + "\n", encoding="utf-8", newline="\n"
    )
