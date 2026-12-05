"""Compare champion experience, NICE and a historical composition Transformer on LoL."""

import argparse
import json
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np
import torch
from replay import read
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

from gamematch.models.graph_contrast import GraphContrast
from gamematch.models.nice import choice_factors
from gamematch.models.proficiency import ProficiencyCongruency


def examples(data):
    history = defaultdict(lambda: deque(maxlen=8))
    count, wins = Counter(), Counter()
    roles = {r: i + 1 for i, r in enumerate(("Top", "Jungle", "Mid", "Bot", "Support"))}
    champs = {}
    train, test = [], []
    for day, daily in data.groupby(data.date.str[:10], sort=True):
        pending = []
        for _, g in daily.groupby("game_id", sort=False):
            if set(g.role) != roles.keys():
                continue
            g = g.assign(slot=g.role.map(roles)).sort_values(["team_id", "slot"])
            current, past, experience, choices = [], [], [], []
            for i, row in enumerate(g.itertuples()):
                c = row.champion_name
                if day < "2024":
                    champs.setdefault(c, len(champs) + 1)
                cid = champs.get(c, 0)
                context = (int(day[5:7]) - 1) // 3 + 1
                player, key = row.player_id, (row.player_id, c)
                # A single unknown patch embedding reflects missing game version.
                current.append([cid, 0])
                events = list(history[player])
                past.append(events + [[0] * 5] * (8 - len(events)))
                experience.append(((wins[key] + 1) / (count[key] + 2), np.log1p(count[key])))
                choices.append((player, context, c))
                pending.append((player, key, [cid, 0, row.slot, i // 5 + 1, int(row.win) + 1]))
            kills = g.team_kills.to_numpy()
            rec = (
                current,
                past,
                experience,
                choices,
                int(g.win.iloc[0]),
                int(abs(kills[0] - kills[5]) <= 5),
            )
            if "2023" <= day < "2024":
                train.append(rec)
            elif day >= "2024-01-02":
                test.append(rec)
        # Account for missing end times by releasing all results on the following day.
        for player, key, event in pending:
            history[player].append(event)
            count[key] += 1
            wins[key] += event[-1] - 1
    return train, test, len(champs) + 1


def evaluate(directory):
    torch.manual_seed(20261205)
    torch.set_num_threads(2)
    rows = read(directory)
    train, test, vocab = examples(rows[rows.date >= "2022"])
    # A fixed evenly spaced subsample keeps the CPU experiment portable.
    train = [train[i] for i in np.linspace(0, len(train) - 1, 3000, dtype=int)]
    test = [test[i] for i in np.linspace(0, len(test) - 1, 1500, dtype=int)]
    factors = choice_factors((triple for r in train for triple in r[3]), rank=6)

    def arrays(records):
        current = torch.tensor([r[0] for r in records]).reshape(-1, 2, 5, 2)
        past = torch.tensor([r[1] for r in records]).reshape(-1, 2, 5, 8, 5)
        experience = np.array([r[2] for r in records]).reshape(-1, 2, 5, 2)
        # Ordered roles, plus team means and dispersions of the two prior-history features.
        tabular = np.concatenate(
            (
                experience.reshape(len(records), -1),
                experience.mean(2).reshape(len(records), -1),
                experience.std(2).reshape(len(records), -1),
            ),
            axis=1,
        )
        zero = np.zeros(6)
        nice = np.array(
            [
                [
                    np.concatenate([axis.get(k, zero) for axis, k in zip(factors, triple)])
                    for triple in r[3]
                ]
                for r in records
            ]
        )
        return (
            current,
            past,
            tabular,
            nice.reshape(len(records), -1),
            np.array([r[4] for r in records]),
        )

    x, past, exp, nice, y = arrays(train)
    xt, past_t, exp_t, nice_t, yt = arrays(test)
    probs = {"constant": np.full(len(yt), y.mean())}
    gb = GradientBoostingClassifier(n_estimators=55, learning_rate=0.14, random_state=0)
    probs["champion_experience"] = gb.fit(exp, y).predict_proba(exp_t)[:, 1]
    mlp = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(64, 32), max_iter=50, early_stopping=True, random_state=0
        ),
    )
    probs["nice_calendar_context"] = mlp.fit(nice, y).predict_proba(nice_t)[:, 1]
    model = ProficiencyCongruency(vocab, patches=1)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0005)
    labels = torch.tensor(y, dtype=torch.float32)
    for _ in range(6):
        for idx in torch.randperm(len(y)).split(64):
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(model(x[idx], past[idx]), labels[idx]).backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        probs["proficiency_congruency"] = torch.cat(
            [model(a, b).sigmoid() for a, b in zip(xt.split(64), past_t.split(64))]
        ).numpy()
    ally = np.zeros((vocab, vocab))
    opposition = np.zeros_like(ally)
    for sides in x[..., 0].numpy():
        for a, b in (sides, sides[::-1]):
            np.add.at(ally, (a[:, None], a), 1)
            np.add.at(opposition, (a[:, None], b), 1)
    np.fill_diagonal(ally, 0)

    def normalized(graph):
        return torch.tensor(graph / graph.sum(1, keepdims=True).clip(1), dtype=torch.float32)

    graph_model = GraphContrast(normalized(ally), normalized(opposition))
    balanced = torch.tensor([r[5] for r in train], dtype=torch.float32)
    optimizer = torch.optim.Adam(graph_model.parameters(), lr=0.001)
    for _ in range(6):
        for idx in torch.randperm(len(y)).split(64):
            optimizer.zero_grad()
            graph_model.loss(x[idx, ..., 0], past[idx], labels[idx], balanced[idx]).backward()
            optimizer.step()
    graph_model.eval()
    with torch.no_grad():
        probs["kegc_adaptation"] = torch.cat(
            [graph_model(a[..., 0], b)[0].sigmoid() for a, b in zip(xt.split(64), past_t.split(64))]
        ).numpy()
    return {
        "train_games": len(y),
        "test_games": len(yt),
        "seed": 20261205,
        "metrics": {
            k: {"log_loss": log_loss(yt, p), "auc": roc_auc_score(yt, p)} for k, p in probs.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        result = evaluate(args.data)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
