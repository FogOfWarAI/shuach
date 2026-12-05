"""Frozen professional LoL profiles, held-out team residuals and BalanceNet."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from replay import read
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.nn import functional as F

from gamematch.models.team_profiles import GhostReconProfiles, TeamPlayerEffect


def evaluate(directory):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    df = read(directory)
    pre = df[df.date < "2022"]
    stats = pre.groupby("player_id")[["win", "kda", "gold_per_minute"]].mean()
    stats["log_games"] = np.log1p(pre.groupby("player_id").size())
    stats[:] = StandardScaler().fit_transform(stats)
    ids = {}
    sets = []
    for year in ("2022", "2023", "2024"):
        rows = df[df.date.str.startswith(year) & (df.date.str[:10] != year + "-01-01")]
        players = rows.player_id.to_numpy().reshape(-1, 2, 5)
        attributes = stats.reindex(players.ravel()).fillna(0).to_numpy().reshape(-1, 2, 5, 4)
        labels = rows.win.to_numpy().reshape(-1, 10)[:, 0].astype(int)
        if year < "2024":
            for player in players.ravel():
                ids.setdefault(player, len(ids) + 1)
        encoded = np.array([ids.get(p, 0) for p in players.ravel()]).reshape(players.shape)
        sets.append((players, attributes, labels, torch.tensor(encoded)))

    def delta(s):
        avg = s[1].mean(2)
        return avg[:, 0] - avg[:, 1]

    base = LogisticRegression().fit(delta(sets[0]), sets[0][2])
    effect = TeamPlayerEffect().fit(
        sets[0][0], base.predict_proba(delta(sets[0]))[:, 1], sets[0][2]
    )

    def stacked(s):
        return np.column_stack(
            (base.decision_function(delta(s)), [effect.difference(sides) for sides in s[0]])
        )

    calibration = LogisticRegression().fit(stacked(sets[1]), sets[1][2])
    test = sets[2]
    predictions = {
        "proficiency_only": base.predict_proba(delta(test))[:, 1],
        "with_team_effect": calibration.predict_proba(stacked(test))[:, 1],
    }
    reg = LogisticRegression().fit(stacked(sets[1])[:, :1], sets[1][2])
    predictions["calibrated_proficiency_only"] = reg.predict_proba(stacked(test)[:, :1])[:, 1]
    net = GhostReconProfiles(len(ids) + 1, 4)
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    attrs = torch.tensor(np.concatenate([s[1] for s in sets[:2]]), dtype=torch.float32)
    train_ids = torch.cat([s[3] for s in sets[:2]])
    labels = torch.tensor(np.concatenate([s[2] for s in sets[:2]]), dtype=torch.float32)
    for _ in range(8):
        for batch in torch.randperm(len(labels)).split(256):
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(
                net(train_ids[batch], attrs[batch]), labels[batch]
            ).backward()
            opt.step()
    with torch.no_grad():
        predictions["balance_net"] = (
            net(test[3], torch.tensor(test[1], dtype=torch.float32)).sigmoid().numpy()
        )
    return {
        "yearly_games": [len(s[2]) for s in sets],
        "metrics": {
            name: {"log_loss": log_loss(test[2], p), "auc": roc_auc_score(test[2], p)}
            for name, p in predictions.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(evaluate(args.data), indent=2) + "\n", encoding="utf-8", newline="\n"
    )
