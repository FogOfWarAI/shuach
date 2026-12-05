"""League-transfer win forecasting with available team-game graph neighborhoods."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from replay import DIGESTS
from sklearn.metrics import accuracy_score, log_loss
from torch.nn import functional as F

from gamematch.models.gcn_wp import TeamGameGraph, TeamGraphPredictor

COLUMNS = [
    "player_kills",
    "total_minions_killed",
    "gold_earned",
    "total_damage_dealt_to_champions",
    "wards_placed",
    "tower_kills",
    "inhibitor_kills",
    "dragon_kills",
    "baron_kills",
]


def design(data):
    frames = []
    for name in ("raw/game_metadata.csv", "raw/game_players_stats.csv"):
        f = data / name
        if hashlib.sha256(f.read_bytes()).hexdigest() != DIGESTS[name]:
            raise ValueError(f"unexpected {name}")
        frames.append(pd.read_csv(f))
    meta, stats = frames
    mask = meta.league_name.isin(["LPL", "LCK", "LCS"])
    rows = stats.merge(meta[mask][["game_id", "date", "league_name"]], validate="many_to_one")
    agg = {k: ("sum" if i < 5 else "first") for i, k in enumerate(COLUMNS)}
    agg.update({"win": "first", "player_id": "nunique", "date": "first", "league_name": "first"})
    team = rows.dropna(subset=COLUMNS).groupby(["game_id", "team_id"]).agg(agg).reset_index()
    samples, y = {}, {}
    for league in ("LPL", "LCK", "LCS"):
        graph = TeamGameGraph(len(COLUMNS))
        samples[league], y[league] = [], []
        games = team[team.league_name == league].sort_values(["date", "game_id", "team_id"])
        for date, block in games.groupby(games.date.str[:10], sort=False):
            staged = []
            for _, g in block.groupby("game_id", sort=False):
                if len(g) != 2 or (g.player_id != 5).any() or g.win.nunique() != 2:
                    continue
                a, b = ids = g.team_id.tolist()
                use = (
                    (league == "LPL" and date < "2023")
                    or (league == "LCK" and "2023-01-02" <= date < "2024")
                    or (league == "LCS" and date >= "2024-01-02")
                )
                if use and a in graph.latest and b in graph.latest:
                    samples[league].append([graph.team_inputs(a), graph.team_inputs(b)])
                    y[league].append(float(g.win.iloc[0]))
                features = g[COLUMNS].to_numpy()
                staged.append((ids, features[0] - features[1]))
            for ids, delta in staged:
                graph.append(ids, delta)
    return samples, y


def evaluate(data):
    samples, y = design(data)
    train = np.array(samples["LPL"])
    scale = np.maximum(train[:, :, 0, :].std((0, 1)), 1e-6)
    x = {k: torch.tensor(np.array(v) / scale, dtype=torch.float32) for k, v in samples.items()}
    target = torch.tensor(y["LPL"], dtype=torch.float32)
    report = {}
    torch.set_num_threads(1)
    for mode in ("raw", "gcn", "chebyshev"):
        runs = []
        for seed in (0, 1, 2):
            torch.manual_seed(seed)
            model = TeamGraphPredictor(len(COLUMNS), mode)
            opt = torch.optim.Adam(model.parameters(), lr=0.003)
            best = np.inf
            for epoch in range(1, 41):
                for ids in torch.randperm(len(target)).split(128):
                    opt.zero_grad()
                    F.binary_cross_entropy_with_logits(model(x["LPL"][ids]), target[ids]).backward()
                    opt.step()
                with torch.no_grad():
                    valid = torch.sigmoid(model(x["LCK"])).numpy()
                    loss = log_loss(y["LCK"], valid)
                    if loss < best:
                        best, best_epoch = loss, epoch
                        state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(state)
            with torch.no_grad():
                p = torch.sigmoid(model(x["LCS"])).numpy()
            runs.append(
                {
                    "seed": seed,
                    "selected_epoch": best_epoch,
                    "validation_log_loss": best,
                    "test_log_loss": log_loss(y["LCS"], p),
                    "test_accuracy": accuracy_score(y["LCS"], p >= 0.5),
                }
            )
        report[mode] = runs
    return {
        "games": {k: len(v) for k, v in y.items()},
        "train": "LPL",
        "validation": "LCK",
        "test": "LCS",
        "input_fields": COLUMNS,
        "models": report,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(evaluate(args.data), indent=2) + "\n", encoding="utf-8", newline="\n"
    )
