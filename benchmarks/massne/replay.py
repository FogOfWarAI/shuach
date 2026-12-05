"""MassNE on the authors' public StarCraft II simulator battle outcomes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import GroupShuffleSplit
from torch.nn import functional as F

from gamematch.models.massne import MassNE

DIGESTS = {
    "plain": "ed55604888d42075afdafab36a14b1373955b62536e514babbece3e7af7f4879",
    "corrid": "cead536ebc48365044385ac68acfaf8f3b6f0dc56789cebf3d4659f3d9fd9bdd",
    "bush": "f71d0fbf8a003f770ec1c1102e997a1d917913053691cfcc388e2ff095f103f6",
}


def scores(y, p):
    return {
        "samples": len(y),
        "log_loss": float(log_loss(y, p)),
        "accuracy": float(accuracy_score(y, p > 0.5)),
    }


def benchmark(file, digest, epochs, seed):
    if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
        raise ValueError(f"unexpected dataset digest for {file}")
    battles = torch.load(file, weights_only=True, map_location="cpu")
    types = sorted({u for a, b, _ in battles for side in (a, b) for u in side})
    columns = {u: i for i, u in enumerate(types)}
    x, y, groups = [], [], []
    for a, b, win_rate in battles:
        if win_rate == 0.5:
            continue
        armies = np.zeros((2, len(types)), dtype=np.int64)
        for side, team in enumerate((a, b)):
            for unit, count in team.items():
                armies[side, columns[unit]] = count
        x.append(armies)
        y.append(win_rate > 0.5)
        # Both orientations and any repeats of a lineup pair belong to a single split.
        groups.append(tuple(sorted((tuple(sorted(a.items())), tuple(sorted(b.items()))))))
    ids = {pair: i for i, pair in enumerate(sorted(set(groups)))}
    g = np.array([ids[pair] for pair in groups])
    x, y = torch.tensor(np.stack(x)), torch.tensor(y, dtype=torch.float32)
    train, held = next(GroupShuffleSplit(test_size=0.2, random_state=1729).split(g, groups=g))
    va, te = next(GroupShuffleSplit(test_size=0.5, random_state=1730).split(held, groups=g[held]))
    valid, test = held[va], held[te]
    delta = (x[:, 0] - x[:, 1]).numpy()
    base = LogisticRegression(fit_intercept=False, max_iter=1000).fit(delta[train], y[train])
    torch.manual_seed(seed)
    model = MassNE(len(types))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    chosen = None
    valid_loss = np.inf
    rng = np.random.default_rng(seed)
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in np.array_split(rng.permutation(train), int(np.ceil(len(train) / 512))):
            optimizer.zero_grad()
            logits = model(x[batch, 0], x[batch, 1])
            # Equation 10 sums BCE across samples. Express the objective per battle.
            loss = F.binary_cross_entropy_with_logits(
                logits, y[batch]
            ) + model.monotonicity_loss() / len(batch)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            prediction = model(x[valid, 0], x[valid, 1])
            nll = F.binary_cross_entropy_with_logits(prediction, y[valid]).item()
            if nll < valid_loss:
                valid_loss = nll
                chosen = (epoch, {k: v.clone() for k, v in model.state_dict().items()})
    model.load_state_dict(chosen[1])
    with torch.no_grad():
        prob = model(x[test, 0], x[test, 1]).sigmoid().numpy().astype(float)
    return {
        "source_rows": len(battles),
        "decisive_rows": len(y),
        "unique_lineup_pairs": len(ids),
        "n_units": len(types),
        "train": len(train),
        "validation": len(valid),
        "test": len(test),
        "training_seed": seed,
        "selected_epoch": chosen[0],
        "validation_log_loss": valid_loss,
        "massne": scores(y[test], prob),
        "linear_count_difference": scores(y[test], base.predict_proba(delta[test])[:, 1]),
        "sha256": digest,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "data", type=Path, help="directory containing the author's plain, corrid and bush files"
    )
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.epochs < 1:
        ap.error("epochs must be positive")
    torch.set_num_threads(2)
    results = {
        terrain: benchmark(args.data / terrain, digest, args.epochs, args.seed)
        for terrain, digest in DIGESTS.items()
    }
    args.output.write_text(
        json.dumps(
            {
                "source": "https://github.com/firepd/MassNE/tree/489435bd07036d586d9a85629650a71635124c95/data",
                "split": "80/10/10 by unordered lineup pair; split seeds 1729 and 1730; lowest validation log loss",
                "max_epochs": args.epochs,
                "torch_version": str(torch.__version__),
                "results": results,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
