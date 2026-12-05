"""Summarize measured Elo-RCC folds while preserving dataset, budget and capacity."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def summarize(folder):
    cells = defaultdict(list)
    original = json.loads((folder / "elo-rcc.json").read_text())
    for f in original["folds"]:
        cells["rps", 3, 100].append(
            (f["fold"], f["test_accuracy"], f["small_k_elo_test_accuracy"], "elo-rcc.json")
        )
    for path in sorted(folder.glob("counter-*.json")):
        if path.name == "counter-grid.json":
            continue
        run = json.loads(path.read_text())
        for f in run["folds"]:
            cells[run.get("game", "hearthstone"), run["M"], run["epochs"]].append(
                (f["fold"], f["test"]["elo_rcc"], f["test"]["elo_small_k"], path.name)
            )
    rows = []
    for (game, m, epochs), scores in sorted(cells.items()):
        folds, model, control, files = zip(*sorted(scores))
        if len(set(folds)) != len(folds):
            raise ValueError(f"duplicate folds for {game}, M={m}, epochs={epochs}")
        rows.append(
            {
                "game": game,
                "categories": m,
                "epochs": epochs,
                "folds": list(folds),
                "source_results": sorted(set(files)),
                "rcc_accuracy": float(np.mean(model)),
                "rcc_fold_sd": float(np.std(model, ddof=1)) if len(model) > 1 else None,
                "small_k_elo_accuracy": float(np.mean(control)),
            }
        )
    return {
        "paper": "Tables 1 and 2",
        "metric": "held-out strength relation accuracy",
        "cells": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(json.dumps(summarize(args.results), indent=2) + "\n", encoding="utf-8")
