"""Memory-bounded replay of the released Hearthstone deck-versus-deck records."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from elo_rcc import train


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_rows(path, ids):
    chunks = []
    for frame in pd.read_csv(path, chunksize=200000):
        for name in pd.unique(frame[["Deck", "Opponent Deck"]].to_numpy().ravel()):
            ids.setdefault(name, len(ids))
        if len(ids) >= 256 or not frame.Result.isin([0, 1]).all():
            raise ValueError("expected binary match outcomes and fewer than 256 decks")
        chunks.append(
            np.column_stack(
                (frame.Deck.map(ids), frame["Opponent Deck"].map(ids), frame.Result)
            ).astype("uint8")
        )
    return np.concatenate(chunks)


def assess(data, ratings, logits, counters):
    n = len(ratings)
    count = np.zeros((n, n), dtype=np.int64)
    win = np.zeros((n, n))
    for start in range(0, len(data), 200000):
        a, b, y = data[start : start + 200000].T
        np.add.at(count, (a, b), 1)
        np.add.at(win, (a, b), y)
    both = count + count.T
    score = win + count.T - win.T
    np.fill_diagonal(both, np.diag(count))
    np.fill_diagonal(score, np.diag(win))
    truth = np.divide(score, both, out=np.full_like(score, 0.5), where=both > 0)
    idx = logits.argmax(axis=1)
    elo = 1 / (1 + 10 ** ((ratings[None, :] - ratings[:, None]) / 400))

    def signs(x):
        return np.where(x < 0.499, -1, np.where(x > 0.501, 1, 0))

    def accuracy(p):
        return float(np.sum(count * (signs(truth) == signs(p))) / count.sum())

    return {
        "elo_small_k": accuracy(elo),
        "elo_rcc": accuracy(np.clip(elo + counters[np.ix_(idx, idx)], 0, 1)),
    }


def evaluate(folder, folds, epochs, capacity):
    results = []
    for fold in folds:
        ids = {}
        paths = [
            folder / f"hearthstone_ranking_gold_{fold}_{split}.csv" for split in ["train", "test"]
        ]
        tr, te = [read_rows(p, ids) for p in paths]
        state = train(tr, epochs, fold, capacity, len(ids))
        results.append(
            {
                "fold": fold,
                "train_size": len(tr),
                "test_size": len(te),
                "decks": len(ids),
                "train": assess(tr, *state),
                "test": assess(te, *state),
                "split_sha256": [checksum(path) for path in paths],
            }
        )
    return {
        "source": "https://zenodo.org/records/13383407",
        "M": capacity,
        "epochs": epochs,
        "folds": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--capacity", type=int, default=3)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(
        json.dumps(evaluate(args.folder, args.folds, args.epochs, args.capacity), indent=2) + "\n",
        encoding="utf-8",
    )
