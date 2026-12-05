"""Assess DU loss on champion picks and events available at the 15-minute game clock."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from replay import DIGESTS
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.metrics import accuracy_score, log_loss
from torch import nn
from torch.nn import functional as F

from gamematch.models.uncertainty import UncertainClassifier

EVENT_SHA = "be332f4c0e68c1b37a48d0517ca143220b08ef5bac6bf65e0d5daadbc1059a0f"
TYPES = ["player_kill", "drake_kill", "rift_herald_kill", "baron_nashor_kill", "tower_kill"]


def event_inputs(root):
    files = ("raw/game_metadata.csv", "raw/game_players_stats.csv", "raw/game_events.csv")
    for f in files:
        if hashlib.sha256((root / f).read_bytes()).hexdigest() != DIGESTS.get(f, EVENT_SHA):
            raise ValueError(f"unexpected checksum for {f}")
    meta = pd.read_csv(root / files[0], usecols=["game_id", "date"])
    stats = pd.read_csv(
        root / files[1],
        usecols=["game_id", "player_id", "team_id", "champion_name", "game_length", "win"],
    )
    events = pd.read_csv(
        root / files[2], usecols=["game_id", "timestamp", "event_type", "killer_id"]
    )
    anchors = stats[stats.game_length >= 900].merge(meta, validate="many_to_one").dropna()
    before = events[(events.timestamp <= 900) & events.event_type.isin(TYPES)].dropna()
    before = before.merge(
        anchors[["game_id", "player_id", "team_id"]],
        left_on=["game_id", "killer_id"],
        right_on=["game_id", "player_id"],
        validate="many_to_one",
    )
    counts = before.groupby(["game_id", "team_id", "event_type"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=TYPES, fill_value=0)
    return anchors, counts


def design(root):
    anchors, counts = event_inputs(root)
    rows = anchors.sort_values(["date", "game_id", "team_id"])
    champs = {
        name: i
        for i, name in enumerate(sorted(rows.loc[rows.date < "2023", "champion_name"].unique()))
    }
    x, y, split = [], [], []
    for game_id, g in rows.groupby("game_id", sort=False):
        groups = list(g.groupby("team_id", sort=True))
        if (
            len(groups) != 2
            or g.player_id.nunique() != 10
            or g.win.nunique() != 2
            or any(len(side) != 5 or side.win.nunique() != 1 for _, side in groups)
        ):
            continue
        day = g.date.iloc[0][:10]
        if day in ("2023-01-01", "2024-01-01"):
            continue
        z = np.zeros(len(champs) + len(TYPES))
        for sign, (team, side) in zip((1, -1), groups):
            for name in side.champion_name:
                if name in champs:
                    z[champs[name]] += sign
            if (game_id, team) in counts.index:
                z[len(champs) :] += sign * counts.loc[(game_id, team)].to_numpy()
        x.append(z)
        y.append(int(groups[0][1].win.iloc[0]))
        split.append(0 if day < "2023" else 1 if day < "2024" else 2)
    x, y, split = np.array(x), np.array(y), np.array(split)
    scale = np.maximum(x[split == 0].std(0), 0.05)
    return [
        (
            torch.tensor((x[split == k] / scale), dtype=torch.float32),
            torch.tensor(y[split == k], dtype=torch.long),
        )
        for k in range(3)
    ]


def metrics(y, p):
    pred = p >= 0.5
    conf = np.maximum(p, 1 - p)
    ece = 0.0
    for bin_id in range(10):
        mask = np.minimum((conf * 10).astype(int), 9) == bin_id
        if mask.any():
            ece += mask.mean() * abs((pred[mask] == y[mask]).mean() - conf[mask].mean())
    return {"log_loss": log_loss(y, p), "accuracy": accuracy_score(y, pred), "ece_10_bins": ece}


def evaluate_design(splits, hidden=64):
    (x, y), (xv, yv), (xt, yt) = splits
    report = {}
    torch.set_num_threads(2)
    for seed in (0, 1, 2):
        result = {}
        for uncertain in (False, True):
            torch.manual_seed(seed)
            model = (
                UncertainClassifier(x.shape[1], hidden=hidden)
                if uncertain
                else nn.Sequential(
                    nn.Linear(x.shape[1], hidden),
                    nn.ReLU(),
                    nn.Linear(hidden, hidden),
                    nn.ReLU(),
                    nn.Linear(hidden, 2),
                )
            )
            opt = torch.optim.Adam(model.parameters(), lr=0.0001)
            for _ in range(20):
                for ids in torch.randperm(len(y)).split(256):
                    out = model(x[ids])
                    loss = F.nll_loss(out, y[ids]) if uncertain else F.cross_entropy(out, y[ids])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                if uncertain:
                    p = torch.cat(
                        [model(batch, samples=128).exp()[:, 1] for batch in xt.split(256)]
                    )
                    result["du_loss"] = metrics(yt.numpy(), p.numpy())
                else:
                    v = model(xv).diff(dim=1).flatten().numpy()
                    t = model(xt).diff(dim=1).flatten().numpy()
                    temp = minimize_scalar(
                        lambda logt: log_loss(yv.numpy(), expit(v / np.exp(logt))),
                        bounds=(-3, 3),
                        method="bounded",
                    )
                    result["ce"] = metrics(yt.numpy(), expit(t))
                    result["temperature_scaled_ce"] = metrics(yt.numpy(), expit(t / np.exp(temp.x)))
                    result["temperature"] = float(np.exp(temp.x))
        report[str(seed)] = result
    return {
        "train": len(y),
        "validate": len(yv),
        "test": len(yt),
        "seeds": report,
    }


def evaluate(root):
    return {
        **evaluate_design(design(root)),
        "event_file_sha256": EVENT_SHA,
        "clock_seconds": 900,
        "event_types": TYPES,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(evaluate(args.data), indent=2) + "\n", encoding="utf-8", newline="\n"
    )
