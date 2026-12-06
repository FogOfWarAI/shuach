"""Replay PIE Table II and the 80% training point of Fig. 3 on Halo 2 LargeTeam."""

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F

from gamematch.models.pie import PIERating
from gamematch.models.survey_team_effects import MonotoneTeamRating

EMPIRICAL = np.array([[0.5, 0.70, 0.40], [0.30, 0.5, 1.0], [0.60, 0.0, 0.5]])
LARGE_SHA = "5a7826c2e8759925bf554904d1a8dc81dfb6b2c02a085d0b2f8e852e3dfc3444"
SMALL_SHA = "ce619d1a0505bf15e1e8e6c34c36e43f404af44c9d3395fef80b6229700b4521"


def go(seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = PIERating(3, dimension=8)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    pairs = list(combinations(range(3), 2))
    ids = torch.tensor(pairs)
    counts = np.zeros((3, 3), dtype=int)
    for index in rng.integers(len(pairs), size=900):
        a, b = pairs[index]
        winner = int(rng.random() >= EMPIRICAL[a, b])
        counts[(b, a) if winner else (a, b)] += 1
        loss = -model.player_logits(ids[index]).log_softmax(-1)[winner]
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    estimated = np.eye(3) * 0.5
    with torch.no_grad():
        for (a, b), p in zip(pairs, model.player_logits(ids).softmax(-1).tolist()):
            estimated[a, b], estimated[b, a] = p
    frequency = counts / np.maximum(counts + counts.T, 1)
    np.fill_diagonal(frequency, 0.5)
    return {
        "seed": seed,
        "wins": counts.tolist(),
        "predicted": estimated.tolist(),
        "pie_frobenius": float(np.linalg.norm(estimated - EMPIRICAL)),
        "count_frobenius": float(np.linalg.norm(frequency - EMPIRICAL)),
        "cycle_recovered": bool(
            estimated[0, 1] > 0.5 and estimated[1, 2] > 0.5 and estimated[2, 0] > 0.5
        ),
    }


def halo(path, expected=LARGE_SHA):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError("Unexpected Microsoft Halo 2 team release")
    names, teams, labels = {}, [], []
    for _, game in ET.iterparse(path, events=("end",)):
        if game.tag != "TeamGame":
            continue
        scores, rosters = [], []
        for team in game.findall("Teams/Team/PlayerScores"):
            values = list(team)
            rosters.append([names.setdefault(x.text, len(names)) for x in values[::2]])
            scores.append([int(x.text) for x in values[1::2]])
        if len(rosters) != 2 or not all(rosters):
            raise ValueError("Expected two nonempty teams")
        teams.append(rosters)
        labels.append([(1 + np.sign(f(scores[0]) - f(scores[1]))) / 2 for f in (sum, max)])
        game.clear()
    slots = max(len(r) for t in teams for r in t)
    ids = torch.full((len(teams), 2, slots), -1)
    for i, game in enumerate(teams):
        for j, roster in enumerate(game):
            ids[i, j, : len(roster)] = torch.tensor(roster)
    return teams, ids, np.array(labels), len(names)


def metrics(target, probabilities):
    p = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-15, 1 - 1e-15)
    decisive = target != 0.5
    y = target[decisive]
    right = np.sign(p[decisive] - 0.5) == np.sign(y - 0.5)
    signs = np.sign(p - 0.5) * np.sign(target - 0.5)
    defined_tau = signs != 0
    loss = -np.mean(target * np.log(p) + (1 - target) * np.log1p(-p))
    return {
        "nll_including_draws": float(loss),
        "accuracy_decisive": float(right.mean()),
        "auc_decisive": float(roc_auc_score(y, p[decisive])),
        "ndcg_at_1": float(np.where(target == 0.5, 1, (1 + signs) / 2).mean()),
        "mean_defined_match_tau_b": float(signs[defined_tau].mean()) if defined_tau.any() else None,
        "defined_tau_matches": int(defined_tau.sum()),
        "exp_mean_information_gain": float(np.exp(1 - loss / np.log(2))),
    }


def score_teams(teams, ids, players, target, train, valid, test, seed):
    history = []
    best_loss = np.inf
    target_tensor = torch.tensor(np.stack([target, 1 - target], axis=1), dtype=torch.float32)
    for dimension in (2, 4, 8, 16):
        for rate in (0.01, 0.05):
            torch.manual_seed(seed)
            model = PIERating(players, dimension=dimension)
            optimizer = torch.optim.SGD(model.parameters(), lr=rate)
            for i in train:
                logits = model.team_logits(ids[i])
                loss = F.cross_entropy(logits, target_tensor[i])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                loss = float(F.cross_entropy(model.team_logits(ids[valid]), target_tensor[valid]))
            history.append({"dimension": dimension, "lr": rate, "validation_nll": loss})
            if loss < best_loss:
                best_loss = loss
                best = model
                selected = {"dimension": dimension, "lr": rate}
    with torch.no_grad():
        p = best.team_logits(ids[test]).softmax(-1)[:, 0].tolist()
    adaptation = MonotoneTeamRating()
    for i in train:
        # The previous adaptation encodes a single winner. Average its two
        # gradients, evaluated at identical pre-match skills, for tied scores.
        updates = [
            (w, adaptation.gradients(teams[i], j))
            for j, w in enumerate((target[i], 1 - target[i]))
            if w > 0
        ]
        for weight, delta in updates:
            for player, value in delta.items():
                adaptation.skill[player] += weight * value
    control = [adaptation.probabilities(teams[i])[0] for i in test]
    return {
        "seed": seed,
        "test_draws": int((target[test] == 0.5).sum()),
        "selected": selected,
        "candidates": history,
        "paper_pie": metrics(target[test], p),
        "shuach_log_mean_exp": metrics(target[test], control),
        "uniform": metrics(target[test], np.full(len(test), 0.5)),
    }


def run(path):
    torch.set_num_threads(1)
    teams, ids, labels, n_players = halo(path)
    results = {"sum": [], "max": []}
    splits = []
    for seed in range(5):
        order = np.random.default_rng(seed).permutation(len(teams))
        train, valid, test = np.split(order, [len(order) * 8 // 10, len(order) * 9 // 10])
        splits.append(hashlib.sha256(order.astype("<i8").tobytes()).hexdigest())
        for column, name in enumerate(results):
            results[name].append(
                score_teams(teams, ids, n_players, labels[:, column], train, valid, test, seed)
            )
    return {
        "record": 40,
        "doi": "10.1109/CoG64752.2025.11114238",
        "go": {
            "entities": ["alpha_value", "alpha_policy", "Zen"],
            "empirical": EMPIRICAL.tolist(),
            "diagonal": "0.5 placeholder excluded from error by construction",
            "protocol": "Table II. Uniform unordered pairs, 900 independent Bernoulli games "
            "per seed, single pass SGD, d=8, lr=0.05 fixed locally.",
            "runs": [go(seed) for seed in range(5)],
        },
        "large_team": {
            "sha256": LARGE_SHA,
            "games": len(teams),
            "players": n_players,
            "draws_sum_max": (labels == 0.5).sum(axis=0).tolist(),
            "train_validation_test": [len(train), len(valid), len(test)],
            "split_sha256": splits,
            "protocol": "Fig. 3 LargeTeam 80% training point, random 80/10/10, frozen holdout. "
            "Draw target [.5,.5]. Train one SGD step per fixture. Select by validation "
            "cross entropy. Local seeds, encoder widths, grid and tie convention.",
            "per_seed": results,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("large_team", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(run(args.large_team), indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
