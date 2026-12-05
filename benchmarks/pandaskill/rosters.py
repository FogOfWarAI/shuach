"""Post-draft models and skill decomposition on professional LoL matches."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from replay import read
from sklearn.metrics import accuracy_score, log_loss
from torch.nn import functional as F

from gamematch.models.compositions import GameAvatarEmbedding, NeuralCounterTable, NeuralRatingTable


def evaluate(directory):
    torch.set_num_threads(2)
    data = read(directory)
    vocab = {}
    sets = []
    for rows, training in (
        (data[(data.date >= "2022") & (data.date < "2024")], True),
        (data[data.date >= "2024-01-02"], False),
    ):
        rosters, heroes, labels = [], [], []
        for _, g in rows.groupby("game_id", sort=False):
            pairs = list(zip(g.player_id, g.champion_name))
            rosters.append((pairs[:5], pairs[5:]))
            if training:
                for _, champ in pairs:
                    vocab.setdefault(champ, len(vocab) + 1)
            ids = [vocab.get(champ, 0) for _, champ in pairs]
            heroes.append((ids[:5], ids[5:]))
            labels.append(int(g.win.iloc[0]))
        sets.append((rosters, torch.tensor(heroes), torch.tensor(labels, dtype=torch.float32)))
    (train, x, y), (test, xt, yt) = sets
    result = {}

    def measure(name, p):
        p = np.asarray(p)
        result[name] = {
            "accuracy": accuracy_score(yt, p >= 0.5),
            "raw_mse": float(np.mean((p - yt.numpy()) ** 2)),
            "outside_unit_interval": int(((p < 0) | (p > 1)).sum()),
            "clipped_log_loss": log_loss(yt, p.clip(1e-6, 1 - 1e-6)),
        }

    for seed in (0, 1, 2):
        torch.manual_seed(seed)
        size = len(vocab) + 1
        gae, nrt, counter = (
            GameAvatarEmbedding(size),
            NeuralRatingTable(size),
            NeuralCounterTable(size),
        )
        for name, model in (("gae", gae), ("nrt", nrt), ("nct", counter)):
            optimizer = torch.optim.Adam(model.parameters(), lr=0.00025)
            for _ in range(8):
                for idx in torch.randperm(len(y)).split(256):
                    if name == "nct":
                        with torch.no_grad():
                            base = nrt(x[idx]).sigmoid()
                        loss = counter.loss(x[idx], y[idx], base)
                    elif name == "nrt":
                        loss = F.mse_loss(model(x[idx]).sigmoid(), y[idx])
                    else:
                        loss = F.binary_cross_entropy_with_logits(model(x[idx]), y[idx])
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
            with torch.no_grad():
                pred = [
                    (
                        nrt(batch).sigmoid() + counter(batch)
                        if name == "nct"
                        else model(batch).sigmoid()
                    )
                    for batch in xt.split(512)
                ]
            measure(f"{name}_seed_{seed}", torch.cat(pred).numpy())
    return {
        "train_games": len(train),
        "test_games": len(test),
        "training_champions": len(vocab),
        "neural_epochs_per_stage": 8,
        "metrics": result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(evaluate(args.data), indent=2) + "\n", encoding="utf-8", newline="\n"
    )
