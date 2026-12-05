"""Table 1 Blotto or Kuhn, hiding 10% of pairs and scoring nonzero payoff signs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from gamematch.models.ordinal_potential import OrdinalPotential


def evaluate(path, epochs, seeds):
    torch.set_num_threads(1)
    p = np.load(path, allow_pickle=False)
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    signs = np.sign(p)
    results = []
    i, j = np.triu_indices(len(p), 1)
    for seed in seeds:
        mask = np.zeros_like(p, dtype=bool)
        pick = np.random.default_rng(seed).choice(len(i), size=round(0.1 * len(i)), replace=False)
        mask[i[pick], j[pick]] = mask[j[pick], i[pick]] = True
        train = p.copy()
        train[mask] = np.nan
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
        # Scalar transitive predictor, using only observed payoff entries.
        scalar = np.nanmean(train, axis=1)
        preds = {"ordinal": model.payoffs_, "row_mean": scalar[:, None] - scalar[None, :]}
        row = {"seed": seed, "withheld_unordered_pairs": len(pick)}
        for name, matrix in preds.items():
            row[name] = {}
            for split, idx in [("train", ~mask), ("test", mask), ("all", np.ones_like(mask))]:
                scored = idx & (signs != 0)
                row[name][split] = {
                    "pairs": int(scored.sum()),
                    "sign_accuracy": float(np.mean(np.sign(matrix[scored]) == signs[scored])),
                }
        results.append(row)
    return {
        "matrix": path.name,
        "sha256": checksum,
        "players": len(p),
        "epochs": epochs,
        "components": 3,
        "bases": 3,
        "hidden": 200,
        "paper_epochs": 60000,
        "results": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("matrix", type=Path)
    p.add_argument("--epochs", type=int, default=60000)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(
        json.dumps(evaluate(args.matrix, args.epochs, args.seeds), indent=2) + "\n",
        encoding="utf-8",
    )
