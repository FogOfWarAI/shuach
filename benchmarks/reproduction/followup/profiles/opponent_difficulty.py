"""Transfer player-versus-level score models to pre-match MOBA opponent difficulty."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "pandaskill"))
from replay import DIGESTS, read
from transfer import prior


def evaluate(path):
    d = read(path)
    d["day"] = d.date.str[:10]
    d["n"] = 1
    p = prior(d, ["player_id"], ["n", "win"])
    rates = ((2 + p[:, 1]) / (4 + p[:, 0])).reshape(-1, 2, 5)
    opponent = np.repeat(np.flip(rates.mean(axis=2), axis=1), 5, axis=1).ravel()
    train = (d.day < "2024-01-01").to_numpy()
    cut = np.quantile(opponent[train], np.arange(1, 5) / 5)
    tier = np.searchsorted(cut, opponent)
    role = pd.factorize(d.role, sort=True)[0]
    players = pd.factorize(d.player_id, sort=True)[0]
    kills = d.player_kills.clip(upper=10).to_numpy()
    y = (kills[:, None] >= np.arange(1, 11)).astype(float)
    # Each threshold has its own player and difficulty rating. Fit by online
    # logistic residuals over complete day blocks; freeze at the test boundary.
    result = {}

    def metrics(probs):
        crossed = float(np.mean(np.any(np.diff(probs, axis=1) > 1e-9, axis=1)))
        # Sorting a vector of threshold probabilities restores monotonicity.
        probs = np.sort(probs, axis=1)[:, ::-1]
        score = probs.sum(1)
        return {
            "ranked_probability_score_divided_by_10": float(np.mean((probs - y[~train]) ** 2)),
            "capped_kill_mae": float(np.mean(abs(score - kills[~train]))),
            "fraction_with_threshold_crossings_before_sort": crossed,
        }

    prior_y = np.clip(y[train].mean(0), 0.001, 0.999)
    offset = np.log(prior_y / (1 - prior_y))
    result["training_score_distribution"] = metrics(np.tile(prior_y, ((~train).sum(), 1)))
    days = np.unique(d.day.to_numpy(), return_index=True)[1]
    for name, use_player, use_tier in (
        ("role_curve", False, False),
        ("role_opponent_curve", False, True),
        ("player_threshold_array", True, False),
        ("player_opponent_threshold_array", True, True),
    ):
        alpha = np.zeros((players.max() + 1, 10))
        beta = np.zeros((role.max() + 1, 5, 10))
        idx = tier if use_tier else np.zeros(len(tier), dtype=int)
        begin = 0
        for end in [*days[1:], len(d)]:
            s = slice(begin, end)
            if not train[begin]:
                break
            pred = 1 / (
                1 + np.exp(-np.clip(offset + alpha[players[s]] + beta[role[s], idx[s]], -30, 30))
            )
            err = y[s] - pred
            if use_player:
                np.add.at(alpha, players[s], 0.06 * err)
            # Aggregate each role/level's error once per day.
            keys = 5 * role[s] + idx[s]
            for k in np.unique(keys):
                beta[k // 5, k % 5] += 0.12 * err[keys == k].mean(0)
            begin = end
        logits = offset + alpha[players[~train]] + beta[role[~train], idx[~train]]
        result[name] = metrics(1 / (1 + np.exp(-np.clip(logits, -30, 30))))
    # A two-field factorization machine for each score threshold. One-hot
    # player and role-by-opponent context share a rank-four latent interaction.
    torch.manual_seed(45)
    ids = torch.LongTensor(players)
    ctx = torch.LongTensor(5 * role + tier)
    target = torch.FloatTensor(y)
    P = nn.Embedding(int(ids.max()) + 1, 4)
    C = nn.Embedding(25, 4 * 10)
    A = nn.Embedding(int(ids.max()) + 1, 10)
    B = nn.Embedding(25, 10)
    nn.init.normal_(P.weight, std=0.01)
    nn.init.normal_(C.weight, std=0.01)
    nn.init.zeros_(A.weight)
    nn.init.zeros_(B.weight)
    # Unknown players have neutral intercept and latent factors.
    known = np.unique(players[train])

    def logits(ix):
        return (
            torch.FloatTensor(offset)
            + A(ids[ix])
            + B(ctx[ix])
            + (P(ids[ix])[:, :, None] * C(ctx[ix]).reshape(-1, 4, 10)).sum(1)
        )

    opt = torch.optim.Adam(
        [*P.parameters(), *C.parameters(), *A.parameters(), *B.parameters()], lr=0.007
    )
    n = int(train.sum())
    for _ in range(5):
        for ix in torch.randperm(n).split(2048):
            opt.zero_grad()
            nn.functional.binary_cross_entropy_with_logits(logits(ix), target[ix]).backward()
            opt.step()
    with torch.no_grad():
        unseen = np.setdiff1d(np.unique(players), known)
        P.weight[unseen] = 0
        result["two_field_factorization_machine"] = metrics(
            logits(torch.arange(n, len(d))).sigmoid().numpy()
        )
    return {
        "source_sha256": DIGESTS,
        "train_appearances": n,
        "test_appearances": len(d) - n,
        "train_games": n // 10,
        "test_games": (len(d) - n) // 10,
        "opponent_tier_cutoffs": cut.tolist(),
        "target": "Distribution of observed player kills, capped at ten. Levels are five bands of opponent prior-day mean win rate. All learned rating arrays and FM parameters are frozen before 2024.",
        "metrics": result,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    args.output.write_text(
        json.dumps(evaluate(args.data), indent=2, allow_nan=False) + "\n",
        encoding="utf8",
        newline="\n",
    )
