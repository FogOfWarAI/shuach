"""Table 2 rock-paper-scissors, M=3, on the five authors' pre-split folds."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit


@njit
def train(rows, epochs, seed, categories=3, n_players=3):
    """Online steps of EloRccTrainer with reusable arrays for the per-game state."""
    np.random.seed(seed)
    ratings = np.full(n_players, 1000.0)
    logits = np.zeros((n_players, categories))
    residuals = np.zeros_like(logits)
    counters = np.zeros((categories, categories))
    prob = np.empty((2, categories))
    old = np.empty_like(prob)
    cats = np.empty(2, np.int64)
    for _ in range(epochs):
        for idx in np.random.permutation(len(rows)):
            a, b, outcome = int(rows[idx, 0]), int(rows[idx, 1]), rows[idx, 2]
            if np.random.randint(2):
                a, b, outcome = b, a, 1 - outcome
            left, right = ratings[a], ratings[b]
            change = 0.1 * (outcome - 1 / (1 + 10 ** ((right - left) / 400)))
            ratings[a], ratings[b] = left + change, right - change
            target = outcome - 1 / (1 + 10 ** ((ratings[b] - ratings[a]) / 400))
            for side, player in enumerate((a, b)):
                old[side] = logits[player]
                peak = old[side].max()
                total = 0.0
                for c in range(categories):
                    prob[side, c] = np.exp(old[side, c] - peak)
                    total += prob[side, c]
                threshold = np.random.random() * total
                cumulative = 0.0
                category = 0
                for c in range(categories):
                    cumulative += prob[side, c]
                    category += cumulative < threshold
                    prob[side, c] /= total
                cats[side] = min(categories - 1, category)
            i, j = cats
            counters[i, j] += 0.00025 * (target - counters[i, j])
            if i == j:
                counters[i, j] = 0.0
            counters[j, i] = -counters[i, j]
            residuals[a, j] += 0.00025 * (target - residuals[a, j])
            residuals[b, i] += 0.00025 * (-target - residuals[b, i])
            for side, player in enumerate((a, b)):
                best, minimum = 0, np.inf
                for c in range(categories):
                    cost = 0.0
                    for cc in range(categories):
                        cost += abs(counters[c, cc] - residuals[player, cc])
                        if cost >= minimum:
                            break
                    if cost < minimum:
                        best, minimum = c, cost
                for c in range(categories):
                    logits[player, c] = old[side, c] + 0.01 * ((c == best) - prob[side, c])
    return ratings, logits, counters


def evaluate(directory, epochs):
    results = []
    for fold in range(1, 6):
        files = [
            directory / f"rock_paper_scissors_records_{fold}_{part}.csv"
            for part in ("train", "test")
        ]
        tr, te = [pd.read_csv(p).to_numpy() for p in files]
        r, logits, c = train(tr, epochs, fold)
        cats = np.argmax(logits, axis=1)
        elo = 1 / (1 + 10 ** ((r[None, :] - r[:, None]) / 400))
        model = np.clip(elo + c[np.ix_(cats, cats)], 0, 1)

        def accuracy(prob, rows):
            predicted = np.where(
                (prob >= 0.499) & (prob <= 0.501), 0.5, (prob > 0.501).astype(float)
            )
            a, b = rows[:, :2].astype(int).T
            return float(np.mean(predicted[a, b] == rows[:, 2]))

        results.append(
            {
                "fold": fold,
                "training": len(tr),
                "test": len(te),
                "categories": cats.tolist(),
                "authors_split_sha256": [hashlib.sha256(p.read_bytes()).hexdigest() for p in files],
                "train_accuracy": accuracy(model, tr),
                "test_accuracy": accuracy(model, te),
                "small_k_elo_test_accuracy": accuracy(elo, te),
            }
        )
    return {
        "epochs": epochs,
        "M": 3,
        "source": "https://zenodo.org/records/13383407",
        "paper_test_accuracy": 1.0,
        "folds": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folds", type=Path)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(
        json.dumps(evaluate(args.folds, args.epochs), indent=2) + "\n", encoding="utf-8"
    )
