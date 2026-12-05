"""Evaluate the published nine games and strategy-count settings on paired, leak-free splits."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from gamematch.models.ordinal_potential import OrdinalPotential

GAMES = (
    "connect_four",
    "5,3-Blotto",
    "tic_tac_toe",
    "Kuhn-poker",
    "AlphaStar",
    "quoridor(board_size=4)",
    "Blotto",
    "go(board_size=4,komi=6.5)",
    "hex(board_size=3)",
)


def evaluate(task):
    path, n, seed, epochs = task
    torch.set_num_threads(1)
    src = np.load(path, allow_pickle=False)
    rng = np.random.default_rng(seed)
    ix = np.arange(len(src)) if n >= len(src) else np.sort(rng.choice(len(src), n, replace=False))
    p = src[np.ix_(ix, ix)]
    i, j = np.triu_indices(len(p), 1)
    pick = rng.choice(len(i), round(0.1 * len(i)), replace=False)
    test = np.zeros_like(p, dtype=bool)
    test[i[pick], j[pick]] = test[j[pick], i[pick]] = True
    train = p.copy()
    train[test] = np.nan
    model = OrdinalPotential(
        cycles=3,
        bases=3,
        hidden=200,
        epochs=epochs,
        seed=seed,
        cyclic_only=True,
        paper_schedule=True,
    ).fit(train)
    np.fill_diagonal(train, np.nan)
    skill = np.nanmean(train, axis=1)
    mask = test & (p != 0)
    metrics = {
        name: float(np.mean(np.sign(v[mask]) == np.sign(p[mask])))
        for name, v in (("ordinal", model.payoffs_), ("row_mean", skill[:, None] - skill[None, :]))
    }
    return {
        "game": path.stem,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "players": len(p),
        "seed": seed,
        "nonzero_test_pairs": int(mask.sum() // 2),
        "accuracy": metrics,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--epochs", type=int, default=60000)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    tasks = []
    for game in GAMES:
        path = a.data / (game + ".npy")
        k = len(np.load(path, mmap_mode="r"))
        tasks.extend(
            (path, n, seed, a.epochs)
            for n in sorted({min(s, k) for s in (50, 75, 100)})
            for seed in (1, 2, 3)
        )
    rows = []
    with ProcessPoolExecutor(a.workers) as pool:
        for future in as_completed([pool.submit(evaluate, t) for t in tasks]):
            rows.append(future.result())
            rows.sort(key=lambda r: (r["game"], r["players"], r["seed"]))
            a.output.write_text(
                json.dumps(
                    {"epochs": a.epochs, "expected_cells": len(tasks), "results": rows}, indent=2
                )
                + "\n",
                encoding="utf8",
            )
