"""SPN and LPN teammate recommendation ranks on the 50k public YASP release."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata
from sklearn.utils.extmath import randomized_svd

from gamematch.models.teammate_autoencoder import TeammateAutoencoder

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "predictions"))
from yasp_teammates import DIGESTS, networks  # noqa: E402


def rank_metrics(truth, train, pred):
    mask = np.isfinite(truth) & ~np.isfinite(train)
    err = []
    recalls = []
    for i in range(len(truth)):
        unseen = np.flatnonzero(mask[i])
        known = np.flatnonzero(np.isfinite(train[i]))
        if not len(known) or not len(unseen):
            continue
        ids = np.r_[known, unseen]
        # Only held-out links receive a new score. The observed training links
        # are comparison anchors in both lists, as in the paper's MANE.
        original = truth[i, ids]
        estimated = np.r_[train[i, known], pred[i, unseen]]
        err.append(
            np.abs(rankdata(-original)[len(known) :] - rankdata(-estimated)[len(known) :]).mean()
            / len(known)
        )
        if len(unseen) >= 2:
            # Restrict top-1 recall to genuine choices among unobserved links;
            # give tied maxima fractional credit instead of using player IDs.
            target = truth[i, unseen]
            guess = pred[i, unseen]
            tied = guess == guess.max()
            recalls.append(np.mean(target[tied] == target.max()))
    return {
        "mse": float(np.mean((truth[mask] - pred[mask]) ** 2)),
        "mane": float(np.mean(err)),
        "mane_players": len(err),
        "top1_recall": float(np.mean(recalls)) if recalls else None,
        "recall_players": len(recalls),
        "heldout_directions": int(mask.sum()),
    }


def evaluate(a):
    torch.set_num_threads(2)
    freq, games, _, nmeet, short, long = networks(a.matches, a.players, graph_size=1024)
    pairs = np.column_stack(np.where(np.triu(nmeet >= 1, k=1)))
    rows = []
    for seed in (0, 1, 2):
        test = pairs[np.random.default_rng(seed).permutation(len(pairs))[: len(pairs) // 5]]
        i, j = test.T
        for name, v in (("SPN", short), ("LPN", long)):
            truth = np.divide(v, nmeet, out=np.full_like(v, np.nan), where=nmeet > 0)
            train = truth.copy()
            train[i, j] = np.nan
            train[j, i] = np.nan
            baseline = float(np.nanmean(train))
            u, s, vt = randomized_svd(
                np.nan_to_num(train - baseline), n_components=16, random_state=seed
            )
            pred = {
                "training_mean": np.full_like(train, baseline),
                "rank16_svd": (u * s) @ vt + baseline,
                "masked_ae": TeammateAutoencoder().fit(train, seed=seed).weights_,
            }
            rows.append(
                {
                    "seed": seed,
                    "network": name,
                    "metrics": {k: rank_metrics(truth, train, p) for k, p in pred.items()},
                }
            )
    return {
        "record": 165,
        "sha256": DIGESTS,
        "matches": len(games),
        "original_eligible_players": int((freq >= 46).sum()),
        "cohort": "Most active 1024 public accounts; edges require one coappearance. Bilateral holdouts. Original threshold leaves too sparse a graph in this release.",
        "pairs": len(pairs),
        "results": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("matches", "players", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(evaluate(a), indent=2, allow_nan=False) + "\n", encoding="utf8")
