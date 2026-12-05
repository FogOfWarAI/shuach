# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 GameMatch contributors

"""Jointly hold out both directions of teammate links in a professional LoL sample."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gamematch.models.ratings import TrueSkillRating
from gamematch.models.teammate_autoencoder import PerformanceNetwork, TeammateAutoencoder


def evaluate(metadata, stats):
    for path, digest in (
        (metadata, "e05b8b9a1f3f5b28b271da8937febcfa627ea116fefa9b0ea496e1100c1a8caa"),
        (stats, "fa33ab1d7ccf2ac9ca0eb9006773c1a5be1bf9193ae3cc6e7a59ace70d66c753"),
    ):
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("unexpected PandaSkill source checksum")
    torch.set_num_threads(1)
    dates = pd.read_csv(metadata, usecols=["game_id", "date"])
    rows = pd.read_csv(stats, usecols=["game_id", "player_id", "team_id", "win"])
    rows = rows.merge(dates, on="game_id", validate="many_to_one").sort_values(
        ["date", "game_id", "team_id"]
    )
    ratings = TrueSkillRating()
    graph = PerformanceNetwork()
    appearances, matches = Counter(), 0
    for _, game in rows.groupby("game_id", sort=False):
        teams = list(game.groupby("team_id", sort=False))
        if (
            len(teams) != 2
            or any(len(t) != 5 or t.win.nunique() != 1 for _, t in teams)
            or game.player_id.nunique() != 10
            or game.win.nunique() != 2
        ):
            continue
        rosters = [t.player_id.tolist() for _, t in teams]
        before = {
            p: ratings.ratings[p].mu if p in ratings.ratings else 25.0 for p in game.player_id
        }
        ratings.update(rosters, 2 * int(teams[0][1].win.iloc[0]))
        for side in rosters:
            graph.observe(side, [ratings.ratings[p].mu - before[p] for p in side])
            appearances.update(side)
        matches += 1
        if matches == 2500:
            break
    nodes = {p: i for i, (p, _) in enumerate(appearances.most_common(256))}
    report = []
    for name, network in (("short", graph.short), ("long", graph.long)):
        data = np.full((len(nodes), len(nodes)), np.nan)
        for (p, mate), weight in network.items():
            if p in nodes and mate in nodes and graph.meetings[p, mate] >= 2:
                data[nodes[p], nodes[mate]] = weight
        i, j = np.where(np.triu(np.isfinite(data), k=1))
        for seed in range(3):
            sample = np.random.default_rng(seed).permutation(len(i))[: len(i) // 5]
            ix = np.r_[i[sample], j[sample]], np.r_[j[sample], i[sample]]
            train = data.copy()
            train[ix] = np.nan
            model = TeammateAutoencoder().fit(train, seed=seed)
            report.append(
                {
                    "network": name,
                    "seed": seed,
                    "held_out_directed_edges": len(ix[0]),
                    "mean_baseline_mse": float(np.mean((data[ix] - np.nanmean(train)) ** 2)),
                    "model_mse": float(np.mean((data[ix] - model.weights_[ix]) ** 2)),
                }
            )
    return {"matches": matches, "players": len(nodes), "minimum_shared_games": 2, "results": report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("stats", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(evaluate(args.metadata, args.stats), indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
