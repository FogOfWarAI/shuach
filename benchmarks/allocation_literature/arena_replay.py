"""OptMatch pre-draft score on chronologically held-out professional LoL matches."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from gamematch.matching.arena_graphs import arena_histories
from gamematch.matching.pool_models import TeamComparison


def replay(stats, metadata):
    digests = {"players": hashlib.sha256(stats.read_bytes()).hexdigest(),
               "metadata": hashlib.sha256(metadata.read_bytes()).hexdigest()}
    if (digests["players"] != "fa33ab1d7ccf2ac9ca0eb9006773c1a5be1bf9193ae3cc6e7a59ace70d66c753"
            or digests["metadata"] != "e05b8b9a1f3f5b28b271da8937febcfa627ea116fefa9b0ea496e1100c1a8caa"):
        raise ValueError("expected the documented PandaSkill data release")
    stats = pd.read_csv(stats, usecols=["game_id", "player_id", "team_id", "champion_name", "win"])
    dates = pd.read_csv(metadata, usecols=["game_id", "date"])
    data = stats.dropna().merge(dates, on="game_id", validate="many_to_one")
    data = data.sort_values(["date", "game_id", "team_id", "player_id"])
    history, train, test = [], [], []
    for _, g in data.groupby("game_id", sort=False):
        if len(g) != 10 or g.player_id.nunique() != 10 or g.team_id.nunique() != 2:
            continue
        a, b = g.iloc[:5], g.iloc[5:]
        if (a.team_id.nunique() != 1 or b.team_id.nunique() != 1 or a.win.nunique() != 1
                or b.win.nunique() != 1 or a.win.iloc[0] == b.win.iloc[0]):
            continue
        date, y = a.date.iloc[0][:10], bool(a.win.iloc[0])
        if date < "2022-01-01":
            if a.champion_name.nunique() != 5 or b.champion_name.nunique() != 5:
                continue
            teams = [tuple(zip(side.player_id, side.champion_name)) for side in (a, b)]
            history.append(teams if y else teams[::-1])
        elif "2022-01-02" <= date < "2024-01-01":
            train.append((g.player_id.to_list(), y))
        elif date >= "2024-01-02":
            test.append((g.player_id.to_list(), y))
    representations = arena_histories(history)
    prior = (np.zeros(16), np.zeros(16), np.array([0., .5]))

    def fields(games):
        batch = [[representations.get(player, prior) for player in team] for team, _ in games]
        return ([torch.tensor(np.stack([[player[col] for player in both] for both in batch]),
                              dtype=torch.float32).reshape(len(batch), 2, 5, -1) for col in range(3)],
                torch.tensor([float(y) for _, y in games]))
    x, y = fields(train)
    future, labels = fields(test)
    cold = np.array([any(p not in representations for p in team) for team, _ in test])
    summary = {}
    for cols, name in (([2], "basic_only"), ([0, 1, 2], "arena_views")):
        torch.manual_seed(502)
        model = TeamComparison([x[c].shape[-1] for c in cols], width=16)
        optimizer = torch.optim.Adam(model.parameters(), lr=.002)
        for _ in range(20):
            for idx in torch.randperm(len(y)).split(128):
                output = model([x[c][idx] for c in cols])
                # OptMatch uses hinge loss when only the binary result is supplied.
                loss = (1 - (2*y[idx]-1)*output).clamp_min(0).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        with torch.inference_mode():
            prediction = model([future[c] for c in cols]).numpy()
        summary[name] = {"accuracy": float(np.mean((prediction >= 0) == labels.numpy())),
                         "auc": float(roc_auc_score(labels.numpy(), prediction))}
    return {"sha256": digests, "feature_history_games": len(history), "train_games": len(train),
            "test_games": len(test), "test_with_unseen_player": int(cold.sum()), "scores": summary}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stats", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = replay(args.stats, args.metadata)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
