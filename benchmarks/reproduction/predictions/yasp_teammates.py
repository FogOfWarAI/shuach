"""Sapienza et al.'s graph tasks on a public 50,000-match subset of the cited YASP archive."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gamematch.models.ratings import TrueSkillRating
from gamematch.models.teammate_autoencoder import TeammateAutoencoder

DIGESTS = [
    "2386b6974a00439b45e5dd858c02f71ffa0ed64525da28fa7d2d78433a86963f",
    "24ea44754ce332e33d4e5b55155252410ab908dfce7cb7bd547f6d99beb3ca6f",
]


def networks(match_file, players_file, graph_size=512):
    for file, digest in zip((match_file, players_file), DIGESTS):
        if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError("unexpected public YASP sample")
    games = pd.read_csv(match_file, compression="zip").sort_values(["start_time", "match_id"])
    rows = pd.read_csv(
        players_file, compression="zip", usecols=["match_id", "account_id", "player_slot"]
    ).sort_values(["match_id", "player_slot"])
    freq = rows.loc[rows.account_id > 0, "account_id"].value_counts()
    top = {p: i for i, p in enumerate(freq.head(graph_size).index)}
    accounts = rows.account_id.to_numpy().reshape(-1, 10)
    ids = rows.match_id.to_numpy().reshape(-1, 10)
    slots = rows.player_slot.to_numpy().reshape(-1, 10)
    if not (
        np.all(ids == ids[:, 0, None])
        and np.all(slots[:, :5] < 128)
        and np.all(slots[:, 5:] >= 128)
    ):
        raise ValueError("expected two consistent five-player sides")
    accounts[accounts == 0] = -np.arange(1, (accounts == 0).sum() + 1)
    row_for = dict(zip(ids[:, 0], range(len(ids))))
    n = len(top)
    meeting = np.zeros((n, n))
    exposure = np.zeros((n, n))
    short = np.zeros((n, n))
    long = np.zeros((n, n))
    ts = TrueSkillRating()
    for game in games.itertuples():
        ids = accounts[row_for[game.match_id]].tolist()
        sides = [ids[:5], ids[5:]]
        before = {p: ts.ratings[p].mu if p in ts.ratings else 25.0 for p in ids if p in top}
        ts.update(sides, 2 * int(game.radiant_win))
        for side in sides:
            members = [p for p in side if p in top]
            for p in members:
                i = top[p]
                cols = [top[m] for m in members if m != p]
                change = ts.ratings[p].mu - before[p]
                exposure[i] *= np.exp(-1)
                exposure[i, cols] = 1
                short[i, cols] += change
                meeting[i, cols] += 1
                long[i] += change * exposure[i]
        for p in ids:
            if p < 0:
                del ts.ratings[p]
    return freq, games, accounts, meeting, short, long


def evaluate(match_file, players_file):
    freq, games, accounts, meeting, short, long = networks(match_file, players_file)
    qualified = sum(freq >= 46)
    original_edges = np.triu(meeting[:qualified, :qualified] >= 1, k=1)
    pairs = np.transpose(np.where(np.triu(meeting >= 2, k=1)))
    results = []
    for name, weights in [("short", short), ("long", long)]:
        data = np.divide(weights, meeting, out=np.full_like(weights, np.nan), where=meeting >= 2)
        for seed in (0, 1, 2):
            hold = pairs[np.random.default_rng(seed).permutation(len(pairs))[: len(pairs) // 5]]
            i, j = hold.T
            idx = (np.r_[i, j], np.r_[j, i])
            train = data.copy()
            train[idx] = np.nan
            predictor = TeammateAutoencoder().fit(train, seed=seed)
            results.append(
                {
                    "network": name,
                    "seed": seed,
                    "holdout_pairs": len(hold),
                    "training_mean_mse": float(np.mean((np.nanmean(train) - data[idx]) ** 2)),
                    "autoencoder_mse": float(np.mean((predictor.weights_[idx] - data[idx]) ** 2)),
                }
            )
    return {
        "record": 165,
        "source": "https://www.kaggle.com/datasets/devinanzelmo/dota-2-matches",
        "original_release": "https://blog.opendota.com/2015/12/20/datadump/",
        "source_sha256": DIGESTS,
        "games": len(games),
        "known_accounts": len(freq),
        "unknown_player_slots": int((accounts < 0).sum()),
        "from_utc": str(pd.to_datetime(games.start_time.min(), unit="s")),
        "to_utc": str(pd.to_datetime(games.start_time.max(), unit="s")),
        "original_46_match_filter": {
            "players": int(qualified),
            "unordered_edges": int(original_edges.sum()),
            "paired_edges_seen_twice": int(
                np.triu(meeting[:qualified, :qualified] >= 2, k=1).sum()
            ),
        },
        "sensitivity": "Top 512 observed players; require two shared matches. Anonymous slots receive fresh, independent priors on every occurrence. Three seeds mask both directions of co-play edges.",
        "sensitivity_eligible_pairs": len(pairs),
        "results": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("match_file", type=Path)
    p.add_argument("players_file", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    a.output.write_text(
        json.dumps(evaluate(a.match_file, a.players_file), indent=2) + "\n", encoding="utf-8"
    )
