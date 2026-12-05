"""Recreate Lin et al.'s 100,000-match RPS experiment (sections 4.1.2, 4.2)."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import KFold

from gamematch.models.compositions import NeuralCounterTable, NeuralRatingTable


def classify(p):
    return (p > 0.501).astype(int) - (p < 0.499).astype(int)


def evaluate(seed):
    rng = np.random.default_rng(seed)
    actions = np.arange(3)
    left, right = np.meshgrid(actions, actions, indexing="ij")
    outcome = torch.tensor(
        np.select([(left - right) % 3 == 1, left == right], [1.0, 0.5], default=0.0).ravel(),
        dtype=torch.float32,
    )
    rosters = torch.tensor(
        np.stack((left.ravel(), right.ravel()), axis=1)[:, :, None] + 1, dtype=torch.long
    )
    pair_id = rng.integers(0, 9, size=100000)
    runs = []
    for fold, (train, test) in enumerate(KFold(5, shuffle=True, random_state=seed).split(pair_id)):
        torch.manual_seed(seed + fold)
        nrt = NeuralRatingTable(4)
        nct = NeuralCounterTable(4, categories=81)
        base = nrt(rosters).sigmoid().detach()
        for model in (nrt, nct):
            opt = torch.optim.Adam(model.parameters(), lr=0.00025)
            for epoch in range(100):
                for group in opt.param_groups:
                    group["lr"] = 0.00025 * (1 - epoch / 100)
                for ix in np.array_split(rng.permutation(train), 20):
                    w = torch.tensor(
                        np.bincount(pair_id[ix], minlength=9) / len(ix), dtype=torch.float32
                    )
                    if model is nrt:
                        predictions = nrt(rosters).sigmoid()
                        loss = ((predictions - outcome).square() * w).sum()
                    else:
                        res, z, entry = nct.components(rosters)
                        error = (res - (outcome - base)).square()
                        embedding = (entry - z.detach()).square().mean((1, 2))
                        commitment = (entry.detach() - z).square().mean((1, 2))
                        mean_penalty = (
                            (nct.codebook.weight.mean(0) - z.detach()).square().mean((1, 2))
                        )
                        loss = (
                            (error + embedding + 0.01 * commitment + 0.25 * mean_penalty) * w
                        ).sum()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            if model is nrt:
                base = nrt(rosters).sigmoid().detach()
        with torch.no_grad():
            counter = (base + nct(rosters)).numpy()
        train_wins = np.bincount(
            pair_id[train], weights=outcome.numpy()[pair_id[train]], minlength=9
        )
        train_count = np.bincount(pair_id[train], minlength=9)
        model_probs = {
            "pairwin_table": train_wins / train_count,
            "nrt": base.numpy(),
            "nct": counter,
        }
        actual = classify(outcome.numpy()[pair_id[test]])
        runs.append(
            {
                k: float(np.mean(classify(p[pair_id[test]]) == actual))
                for k, p in model_probs.items()
            }
        )
    return {
        "record": 60,
        "paper": "https://openreview.net/forum?id=2D36otXvBE",
        "generator": "100,000 uniform independent matchups, three RPS symbols; draws 0.5",
        "split_seed": seed,
        "test_size_each_fold": 20000,
        "network": "NRT then NCT with 81 codebook entries; 100 epochs each; linear learning rate from 0.00025. Mini-batch 4000; 9 distinct pair losses weighted by actual minibatch frequencies. Architecture uses the local Shuach implementation.",
        "paper_table_5_rps_pairwin_tabular_test": 1.0,
        "paper_table_1_fraction": {"nrt": 0.511, "nct": 1.0},
        "folds": runs,
        "mean": {key: float(np.mean([x[key] for x in runs])) for key in runs[0]},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=104)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.write_text(json.dumps(evaluate(args.seed), indent=2) + "\n", encoding="utf-8")
