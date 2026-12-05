"""Prospective score-label transform and ablations of the Ghost Recon transfer to LoL."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import kendalltau
from sklearn.metrics import log_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "profiles"))
from funnet import build, pass_fixtures

from gamematch.models.team_profiles import GhostReconProfiles


def frozen_targets(players, telemetry, seed):
    # Only the initial quarter of complete fixtures supplies the empirical CDF.
    cutoff = (len(players) // 40) * 10
    _, ids = np.unique(players, return_inverse=True)
    rng = np.random.default_rng(seed)
    features = np.argsort(rng.random((ids.max() + 1, 11)), axis=1)[:, :4]
    w = rng.random((len(features), 4))
    w /= w.sum(1, keepdims=True)

    def percentile(x):
        ref = np.sort(x[:cutoff])
        return (
            0.5 + 0.5 * (np.searchsorted(ref, x, "left") + np.searchsorted(ref, x, "right"))
        ) / (1 + len(ref))

    transformed = np.column_stack([percentile(x) for x in telemetry.T])
    selected = np.take_along_axis(transformed, features[ids], axis=1)
    latent = percentile((selected * w[ids]).sum(1))
    return latent, np.where(latent > 0.7, 1.0, np.where(latent < 0.3, 0.0, np.nan))


def evaluate(data):
    seed = 150
    ids, features, win, reply, latent, _ = build(data, seed, target_fn=frozen_targets)
    n = len(ids)
    start = 3 * n // 4
    report = {}
    for individual in [False, True]:
        labels = reply if individual else win
        train = labels[:start].numpy()
        test = labels[start:].numpy()
        known = np.isfinite(test)
        rate = np.nanmean(train)
        pred = {"constant": np.full_like(test, rate)}
        for name in ("history_only", "identity_only", "both"):
            torch.manual_seed(seed)
            model = GhostReconProfiles(int(ids.max()) + 1, 4, width=8)
            opt = torch.optim.SGD(model.parameters(), lr=0.02)
            people = ids if name != "history_only" else torch.zeros_like(ids)
            x = features if name != "identity_only" else torch.zeros_like(features)
            for _ in range(4):
                pass_fixtures(
                    model,
                    opt,
                    people,
                    x,
                    labels,
                    torch.randperm(start),
                    individual=individual,
                    batch_size=64,
                )
            # Strictly frozen models for a prospective holdout.
            with torch.no_grad():
                p = [
                    model(people[i : i + 128], x[i : i + 128], individual=individual)
                    .sigmoid()
                    .numpy()
                    for i in range(start, n, 128)
                ]
            pred[name] = np.concatenate(p)
        scores = {}
        for name, p in pred.items():
            s = {
                "log_loss": log_loss(test[known], p[known], labels=[0, 1]),
                "auc": roc_auc_score(test[known], p[known]),
            }
            if name != "constant" and individual:
                s["match_rank_tau_vs_simulated_latent"] = kendalltau(
                    np.log(np.clip(p, 1e-8, 1)).mean((1, 2)), np.log(latent[start:]).mean(1)
                ).statistic
            scores[name] = s
        report["simulated_reply" if individual else "observed_match_win"] = {
            "heldout_labels": int(known.sum()),
            "models": scores,
        }
    return {
        "seed": seed,
        "train_fixtures": start,
        "test_fixtures": n - start,
        "metrics": report,
        "target": "Four fixed preferences over 11 positively oriented LoL measurements; percentile reference fitted on the first quarter only. No observed satisfaction labels.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    a.output.write_text(
        json.dumps(evaluate(a.data), indent=2, allow_nan=False) + "\n",
        encoding="utf8",
        newline="\n",
    )
