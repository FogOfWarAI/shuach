"""Compare player preferences and team co-pick rules on two masked slots per held-out game."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "pandaskill"))
from replay import DIGESTS, read


def evaluate(path):
    d = read(path)
    fit = (d.date < "2024").to_numpy()
    vocab = sorted(set(d.loc[fit, "champion_name"]))
    index = {c: i for i, c in enumerate(vocab)}
    role_counts = defaultdict(lambda: np.ones(len(vocab), dtype=float))
    player_counts = defaultdict(Counter)
    grouped = np.ones((len(vocab), len(vocab)), dtype=float)
    picks = d.champion_name.to_numpy().reshape(-1, 2, 5)
    roles = d.role.to_numpy().reshape(picks.shape)
    ids = d.player_id.to_numpy().reshape(picks.shape)
    train_games = int(fit.sum() // 10)
    for g in range(train_games):
        for side in range(2):
            champs = [index[c] for c in picks[g, side]]
            for role, p, c in zip(roles[g, side], ids[g, side], champs):
                role_counts[role][c] += 1
                player_counts[p][c] += 1
            grouped[np.ix_(champs, champs)] += 1
    # Association lift over observed co-picks discounts champions popular in all lineups.
    popularity = grouped.diagonal().copy()
    lift = np.log(grouped * train_games * 2 / (popularity[:, None] * popularity))
    rng = np.random.default_rng(384)
    output = defaultdict(list)
    known = 0
    for g in range(train_games, len(picks)):
        for side in range(2):
            slot = rng.integers(5)
            label = index.get(picks[g, side, slot], -1)
            known += label >= 0
            allies = [index[c] for i, c in enumerate(picks[g, side]) if i != slot and c in index]
            blocked = allies + [index[c] for c in picks[g, 1 - side] if c in index]
            role = role_counts[roles[g, side, slot]].copy()
            base = np.log(role / role.sum())
            hist = player_counts[ids[g, side, slot]]
            personal = 8 * role / role.sum()
            for c, n in hist.items():
                personal[c] += n
            personal = np.log(personal / personal.sum())
            assoc = lift[allies].mean(0) if allies else np.zeros(len(vocab))
            for k, score in (
                ("role_frequency", base),
                ("player_role", personal),
                ("role_and_co_pick", base + assoc),
                ("player_role_and_co_pick", personal + assoc),
            ):
                score = score.copy()
                score[blocked] = -np.inf
                order = np.argsort(-score, kind="stable")
                pos = (
                    int(np.flatnonzero(order == label)[0]) + 1
                    if label >= 0 and label not in blocked
                    else np.inf
                )
                output[k].append(pos)
    metrics = {
        k: {
            "top_1": float(np.mean(np.array(v) <= 1)),
            "top_5": float(np.mean(np.array(v) <= 5)),
            "mrr": float(np.mean(1 / np.array(v))),
        }
        for k, v in output.items()
    }
    return {
        "input_sha256": DIGESTS,
        "seed": 384,
        "train_games": train_games,
        "test_games": len(picks) - train_games,
        "test_slots": len(output["role_frequency"]),
        "eligible_known_truths": int(known),
        "training_champions": len(vocab),
        "metrics": metrics,
        "protocol": "Known role, four final allies and five final opponents. Predict a masked pick, conditional on the finished draft; bans and pick order are unobserved. No counterfactual win outcome is assumed.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.write_text(
        json.dumps(evaluate(a.data), indent=2, allow_nan=False) + "\n",
        encoding="utf8",
        newline="\n",
    )
