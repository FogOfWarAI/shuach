"""Halo 2 SmallTeam (sum/max) and FreeForAll (winner/score) with the PIE encoders."""

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from pie_paper import SMALL_SHA, halo, metrics
from scipy.stats import kendalltau
from torch.nn import functional as F

from gamematch.models.pie import PIERating

FFA_SHA = "8bcb93d3eb8bc34ea7f9497e1cc9b24bd709eb111e8ffa6750bfedca62d22d01"


def free_for_all(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != FFA_SHA:
        raise ValueError("Unexpected Microsoft FreeForAll release")
    names, games, scores = {}, [], []
    for _, node in ET.iterparse(path, events=("end",)):
        if node.tag != "MultiPlayerGame":
            continue
        items = list(node.find("PlayerScores"))
        games.append([names.setdefault(x.text, len(names)) for x in items[::2]])
        scores.append([int(x.text) for x in items[1::2]])
        node.clear()
    slots = max(map(len, games))
    ids = torch.full((len(games), slots), -1)
    points = torch.full_like(ids, -torch.inf, dtype=torch.float32)
    for i, (roster, score) in enumerate(zip(games, scores)):
        ids[i, : len(roster)] = torch.tensor(roster)
        points[i, : len(roster)] = torch.tensor(score)
    return ids, points, len(names)


@lru_cache(maxsize=2)
def dataset(path, is_team):
    if is_team:
        _, ids, labels, players = halo(path, SMALL_SHA)
        return ids, torch.as_tensor(labels, dtype=torch.float32), players
    return free_for_all(path)


def ranking_metrics(ids, points, logits):
    present = ids >= 0
    top = (logits == logits.max(-1, keepdim=True).values) & present
    actual = points == points.max(-1, keepdim=True).values
    hit = ((top & actual).sum(-1) / top.sum(-1)).mean()
    taus = []
    for mask, ranks, prediction in zip(present.numpy(), points.numpy(), logits.numpy()):
        tau = kendalltau(ranks[mask], prediction[mask]).statistic
        if np.isfinite(tau):
            taus.append(tau)
    return {
        "ndcg_at_1": float(hit),
        "mean_defined_tau_b": float(np.mean(taus)) if taus else None,
        "defined_tau_matches": len(taus),
    }


def seed_run(args):
    path, task, seed = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    is_team = task in ("sum", "max")
    ids, scores, players = dataset(path, is_team)
    order = np.random.default_rng(seed).permutation(len(ids))
    train, valid, test = np.split(order, [len(ids) * 8 // 10, len(ids) * 9 // 10])
    model = PIERating(players, dimension=8)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    if is_team:
        y = scores[:, int(task == "max")]
        labels = torch.stack((y, 1 - y), dim=-1)
    else:
        gold = (scores == scores.max(-1, keepdim=True).values).float()
        labels = gold / gold.sum(-1, keepdim=True)
        pairs = torch.combinations(torch.arange(ids.size(-1)))
    for i in train:
        if task == "pairs":
            pair_ids = ids[i, pairs]
            keep = (pair_ids >= 0).all(-1)
            pair_scores = scores[i, pairs[keep]]
            p = (1 + (pair_scores[:, 0] - pair_scores[:, 1]).sign()) / 2
            logits = model.player_logits(pair_ids[keep])
            loss = F.cross_entropy(logits, torch.stack((p, 1 - p), dim=-1))
        elif is_team:
            loss = F.cross_entropy(model.team_logits(ids[i]), labels[i])
        else:
            logp = model.player_logits(ids[i]).log_softmax(-1)
            loss = -(logp[ids[i] >= 0] * labels[i][ids[i] >= 0]).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()

    def evaluate(indices):
        logits = torch.cat([model(ids[ix], teams=is_team) for ix in np.array_split(indices, 8)])
        if is_team:
            return metrics(y[indices].numpy(), logits.softmax(-1)[:, 0].numpy())
        return ranking_metrics(ids[indices], scores[indices], logits)

    with torch.no_grad():
        val_scores, test_scores = evaluate(valid), evaluate(test)
    return {
        "seed": seed,
        "split_sha256": hashlib.sha256(order.astype("<i8").tobytes()).hexdigest(),
        "train_validation_test": [len(train), len(valid), len(test)],
        "players": players,
        "validation": val_scores,
        "test": test_scores,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("small", type=Path)
    parser.add_argument("ffa", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    tasks = ("sum", "max", "winner", "pairs")
    jobs = [
        (args.small if t in ("sum", "max") else args.ffa, t, s) for t in tasks for s in range(5)
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        runs = list(pool.map(seed_run, jobs))
    report = {
        "record": 40,
        "sha256": {"small_team": SMALL_SHA, "free_for_all": FFA_SHA},
        "protocol": "Fig. 2 and 3 at 80% training, five random 80/10/10 splits, one SGD "
        "step per training fixture. d=8, lr=.01 fixed locally. Tied winners share "
        "target mass. Score-supervised player training averages CE over all unordered "
        "pairs in the fixture, with half targets for ties; evaluate full match logits. "
        "Kendall tau-b excludes matches with undefined correlation.",
        "per_seed": {t: runs[5 * i : 5 * (i + 1)] for i, t in enumerate(tasks)},
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
