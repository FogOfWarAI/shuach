"""Apply context-sensitive skill inference to observed ATP surfaces with a frozen test year."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import log_loss, roc_auc_score

from gamematch.models.context_factors import ContextFactorRating


def evaluate(root):
    data = []
    files = {}
    for year in range(2010, 2015):
        path = root / f"atp_matches_{year}.csv"
        files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        df = pd.read_csv(path, encoding="latin1").dropna(
            subset=["surface", "winner_id", "loser_id"]
        )
        data.append(df.assign(year=year))
    matches = pd.concat(data, ignore_index=True)
    names = np.unique(matches[["winner_id", "loser_id"]].to_numpy())
    pair = np.searchsorted(names, matches[["winner_id", "loser_id"]].to_numpy())
    rng = np.random.default_rng(20)
    labels = rng.integers(2, size=len(pair))
    sign = labels * 2 - 1
    x = sparse.csr_matrix(
        (np.c_[sign, -sign].ravel(), (np.repeat(np.arange(len(pair)), 2), pair.ravel())),
        shape=(len(pair), len(names)),
    )
    test = (matches.year == 2014).to_numpy()
    surface = matches.surface.to_numpy()
    report = {}
    for key, c in (("context_free", np.zeros(len(pair), dtype=int)), ("surface_specific", surface)):
        chains = []
        for seed in (20, 38, 65, 81):
            model = ContextFactorRating(2, sweeps=100, burn_in=50, seed=seed)
            model.fit(x[~test], c[~test], labels[~test])
            chains.append(model.probabilities(x[test], c[test]))
        p = np.mean(chains, axis=0)
        stats = {}
        for group in [None, *sorted(set(surface[test]))]:
            mask = surface[test] == group if group else np.ones(test.sum(), bool)
            stats[group or "all"] = {
                "n": int(mask.sum()),
                "log_loss": log_loss(labels[test][mask], p[mask]),
                "auc": roc_auc_score(labels[test][mask], p[mask]),
            }
        report[key] = {
            "by_surface": stats,
            "mean_posterior_chain_sd": float(np.std(chains, axis=0, ddof=1).mean()),
        }
    return {
        "train": int((~test).sum()),
        "test": int(test.sum()),
        "input_sha256": files,
        "source": "https://github.com/JeffSackmann/tennis_atp",
        "fit": "SHUACH two-factor probit; frozen 2014; 4 chains of 100 sweeps (50 burn-in) per arm",
        "results": report,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("atp", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.write_text(
        json.dumps(evaluate(a.atp), indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n"
    )
