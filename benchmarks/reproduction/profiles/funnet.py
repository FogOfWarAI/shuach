"""Replicate the source FunNet target, missing replies and ranking protocol on LoL."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import kendalltau
from sklearn.metrics import log_loss
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pandaskill"))
from replay import read  # noqa: E402

from gamematch.models.team_profiles import GhostReconProfiles, enjoyment_targets  # noqa: E402


def build(data, seed, target_fn=enjoyment_targets):
    df = read(data)
    # Player attributes available before the date of the match.
    fields = ["win", "kda", "gold_per_minute"]
    uses = (
        df.assign(day=df.date.str[:10], games=1)
        .groupby(["player_id", "day"])[fields + ["games"]]
        .sum()
    )
    past = uses.groupby(level=0).cumsum() - uses
    means = past[fields].div(past.games.clip(lower=1), axis=0)
    means["experience"] = np.log1p(past.games)
    attrs = df.assign(day=df.date.str[:10]).join(
        means.add_prefix("prior_"), on=["player_id", "day"]
    )
    attrs = attrs[["prior_" + c for c in means.columns]].to_numpy().reshape(-1, 2, 5, 4)
    kd = df.player_kills / (1 + df.player_deaths)
    ally = (kd.groupby([df.game_id, df.team_id]).transform("sum") - kd) / 4
    measures = {
        "duration": df.game_length,
        "total_game_kills": df.groupby("game_id").player_kills.transform("sum"),
        "teammates_kd_relative_to_own": np.minimum(1, ally / np.maximum(kd, 1e-6)),
        "kills": df.player_kills,
        "assists": df.player_assists,
        "survival": 1 / (1 + df.player_deaths),
        "champion_damage": df.total_damage_dealt_to_champions,
        "gold": df.gold_earned,
        "vision": df.wards_placed,
        "team_towers": df.tower_kills,
        "team_dragons": df.dragon_kills,
    }
    latent, replies = target_fn(
        df.player_id, np.column_stack(list(measures.values())), seed=seed
    )
    _, ids = np.unique(df.player_id, return_inverse=True)
    # Regular subsample of fixtures, after constructing histories and labels on all appearances.
    idx = np.arange(0, len(df) // 10, 4)
    ids = torch.tensor((ids + 1).reshape(-1, 2, 5)[idx])
    attrs = attrs[idx]
    n = len(idx) // 4
    mean, sd = attrs[:n].reshape(-1, 4).mean(0), attrs[:n].reshape(-1, 4).std(0)
    attrs = torch.tensor((attrs - mean) / np.maximum(sd, 1e-8), dtype=torch.float32)
    return (
        ids,
        attrs,
        torch.tensor(df.win.to_numpy().reshape(-1, 10)[idx, 0], dtype=torch.float32),
        torch.tensor(replies.reshape(-1, 2, 5)[idx], dtype=torch.float32),
        latent.reshape(-1, 10)[idx],
        list(measures),
    )


def pass_fixtures(
    model, opt, ids, attrs, labels, indices, *, individual, batch_size, collect=False
):
    predictions = []
    for batch in torch.split(torch.as_tensor(indices), batch_size):
        p = model(ids[batch], attrs[batch], individual=individual)
        if collect:
            predictions.append(p.detach().sigmoid().numpy())
        y = labels[batch]
        known = y.isfinite()
        if known.any():
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(p[known], y[known]).backward()
            opt.step()
    if collect:
        return np.concatenate(predictions)


def evaluate(data, seed):
    torch.set_num_threads(1)
    ids, attrs, wins, replies, latent, features = build(data, seed)
    total = len(wins)
    base = total // 4
    folds = np.array_split(np.arange(base, total), 5)
    report = []
    for k in range(1, 5):
        valid, test = folds[k - 1], folds[k]
        row = {"fold": k + 1, "matches": len(test)}
        for individual in (False, True):
            labels = replies if individual else wins

            def fit_and_predict(end, evaluation, lr):
                torch.manual_seed(seed + k)
                model = GhostReconProfiles(int(ids.max()) + 1, 4, width=8)
                opt = torch.optim.SGD(model.parameters(), lr=lr)
                for _ in range(4):
                    pass_fixtures(
                        model,
                        opt,
                        ids,
                        attrs,
                        labels,
                        torch.randperm(end),
                        individual=individual,
                        batch_size=64,
                    )
                return pass_fixtures(
                    model,
                    opt,
                    ids,
                    attrs,
                    labels,
                    evaluation,
                    individual=individual,
                    batch_size=1,
                    collect=True,
                )

            def nll(indices, pred):
                y = labels[indices].numpy()
                mask = np.isfinite(y)
                return log_loss(y[mask], pred[mask], labels=[0, 1])

            rates = (0.01, 0.04)
            lr = min(rates, key=lambda rate: nll(valid, fit_and_predict(valid[0], valid, rate)))
            p = fit_and_predict(test[0], test, lr)
            name = "fun" if individual else "balance"
            row[name + "_nll"] = nll(test, p)
            row[name + "_lr"] = lr
            score = np.log(np.clip(p, 1e-8, 1)).mean((1, 2)) if individual else -abs(p - 0.5)
            row[name + "_match_tau"] = kendalltau(score, np.log(latent[test]).mean(1)).statistic
        row["known_replies"] = int(replies[test].isfinite().sum())
        report.append(row)
    return {
        "seed": seed,
        "sampled_games": total,
        "initial_train_games": base,
        "telemetry": features,
        "target_origin": "constructed reference, not observed player satisfaction",
        "folds": report,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    a.output.write_text(
        json.dumps(evaluate(a.data, 151), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
