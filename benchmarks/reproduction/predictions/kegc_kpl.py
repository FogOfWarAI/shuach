"""Train the KEGC two-view adaptation with developer-authored Honor of Kings edges."""

import argparse
import copy
import hashlib
import json
from collections import defaultdict, deque
from itertools import groupby
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from torch.nn import functional as F

from gamematch.models.graph_contrast import GraphContrast

REV = "afc9ac64d38ef46125eea9866896de202fc44c8e"
BATTLES = "a392a9b9000083e01b3b44c2937dd1f8b1761904ef0cf2e8aee7d154b57d197b"
PLAYERS = "9636eb95d2db972c4a503b17fae8bd7c75fe3d8523a8f2d965ec78c4df237d2b"
ROLES = {r: i + 1 for i, r in enumerate(["对抗路", "打野", "中路", "发育路", "游走"])}


def load_rows(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected release of {path.name}")
    return [json.loads(line) for line in raw.splitlines() if line]


def make_data(battles, people, graph, limits=(3000, 512, 1000)):
    games = load_rows(battles, BATTLES)
    players = {row["battle_id"]: row["players"] for row in load_rows(people, PLAYERS)}
    source = json.loads(graph.read_text(encoding="utf-8"))
    edges = source["edges"]
    # Use released hero IDs as identities with 0 reserved for padding.
    ids = {int(h) for h in edges}
    for v in edges.values():
        for values in v.values():
            ids.update(values)
    ids.update(
        int(d["hid"])
        for game in games
        for d in game["draft"]
        if d["action"] == "pick" and int(d["hid"]) > 0
    )
    lookup = {k: i + 1 for i, k in enumerate(sorted(ids))}
    size = len(lookup) + 1
    ally, enemy = np.zeros((size, size)), np.zeros((size, size))
    for hero, record in edges.items():
        a = lookup[int(hero)]
        for b in record.get("partner", []):
            ally[a, lookup[b]] = 1
        for b in record.get("counters", []):
            enemy[a, lookup[b]] = 1
        for b in record.get("countered_by", []):
            enemy[lookup[b], a] = 1

    def normalize(a):
        return torch.from_numpy((a / a.sum(axis=1, keepdims=True).clip(1)).astype(np.float32))

    history = defaultdict(lambda: deque(maxlen=8))
    examples = [[], [], []]
    for day, daily in groupby(
        sorted(games, key=lambda g: (g["date"], g["battle_id"])), key=lambda g: g["date"]
    ):
        pending = []
        for g in daily:
            names = players.get(g["battle_id"], [])
            if (
                not g["complete"]
                or len(names) != 10
                or len({x[2] for x in names}) != 10
                or any(x[3] not in ROLES or not x[2] for x in names)
            ):
                continue
            draft = {
                (p["camp"], p["hero"]): int(p["hid"])
                for p in g["draft"]
                if p["action"] == "pick" and int(p["hid"]) > 0
            }
            ordered = sorted(names, key=lambda x: (x[0], ROLES[x[3]], x[2]))
            if [n[0] for n in ordered] != ["blue"] * 5 + ["red"] * 5:
                continue
            if any((1 if n[0] == "blue" else 2, n[1]) not in draft for n in ordered):
                continue
            teams = g["stats"]
            gold = [teams.get(s, {}).get("gold") for s in ("blue", "red")]
            if not all(isinstance(a, (int, float)) and a > 0 for a in gold) or g[
                "winner_side"
            ] not in ("blue", "red"):
                continue
            picks, past = [], []
            for side, hero, player, role in ordered:
                camp = 1 if side == "blue" else 2
                pick = lookup[draft[camp, hero]]
                picks.append(pick)
                prev = list(history[player])
                past.append(prev + [[0] * 5] * (8 - len(prev)))
                pending.append(
                    (player, [pick, 0, ROLES[role], camp, int(side == g["winner_side"]) + 1])
                )
            balance = abs(gold[0] - gold[1]) / max(gold) <= 0.10
            fold = 0 if day < "2025" else 1 if day < "2026" else 2
            examples[fold].append((picks, past, int(g["winner_side"] == "blue"), int(balance)))
        for player, value in pending:
            history[player].append(value)

    def tensorize(rows, limit):
        sampled = [rows[i] for i in np.linspace(0, len(rows) - 1, min(limit, len(rows)), dtype=int)]
        picks, past, y, b = zip(*sampled)
        return (
            torch.tensor(picks).reshape(-1, 2, 5),
            torch.tensor(past).reshape(-1, 2, 5, 8, 5),
            torch.tensor(y, dtype=torch.float32),
            torch.tensor(b, dtype=torch.float32),
        )

    meta = {
        "all_source_fixtures": len(games),
        "usable_chronological_splits": [len(a) for a in examples],
        "hero_ids": len(lookup),
        "developer_partner_edges": int(ally.sum()),
        "developer_counter_edges": int(enemy.sum()),
        "guide_pages_available": len(edges),
        "guide_pages_missing": len(source["unavailable_pages"]),
        "graph_snapshot": source["date"],
    }
    return (
        [tensorize(rows, limit) for rows, limit in zip(examples, limits)],
        normalize(ally),
        normalize(enemy),
        meta,
    )


def evaluate(battles, people, graph, limits=(3000, 512, 1000), train_graph=False):
    splits, allies, opponents, meta = make_data(battles, people, graph, limits)
    x, h, y, b = splits[0]
    if train_graph:
        ally_counts, opponent_counts = np.zeros(allies.shape), np.zeros(opponents.shape)
        for (blue, red), win in zip(x.numpy(), y.numpy()):
            for members in (blue, red):
                ally_counts[np.ix_(members, members)] += 1
            winner, loser = (blue, red) if win else (red, blue)
            opponent_counts[np.ix_(winner, loser)] += 1
        np.fill_diagonal(ally_counts, 0)
        total = opponent_counts + opponent_counts.T
        # Positive, evidence-shrunk matchup advantage using training outcomes only.
        counters = np.maximum((opponent_counts + 1) / (total + 2) - 0.5, 0)
        allies, opponents = [
            torch.tensor(m / m.sum(axis=1, keepdims=True).clip(1e-8), dtype=torch.float32)
            for m in (ally_counts, counters)
        ]
        meta["graph_used"] = "Co-pick frequencies and Laplace-smoothed counters from pre-2025 training fixtures only; no guide edges used."
        meta["training_partner_edges"] = int(np.count_nonzero(ally_counts))
        meta["training_counter_edges"] = int(np.count_nonzero(counters))
    torch.set_num_threads(2)
    variants = {}
    for variant in ("both_views_joint", "no_developer_edges", "no_player_history", "outcome_only"):
        torch.manual_seed(114)
        zero = torch.zeros_like(allies)
        net = (
            GraphContrast(zero, zero)
            if variant == "no_developer_edges"
            else GraphContrast(allies, opponents)
        )
        opt = torch.optim.Adam(net.parameters(), lr=0.001)

        def history(v):
            return torch.zeros_like(v) if variant == "no_player_history" else v

        def predict(t):
            p, q, _, _ = t
            with torch.no_grad():
                outputs = [net(a, history(c))[:2] for a, c in zip(p.split(64), q.split(64))]
            return [torch.cat(values).sigmoid().numpy() for values in zip(*outputs)]

        best = float("inf")
        for epoch in range(6):
            net.train()
            for ix in torch.randperm(
                len(x), generator=torch.Generator().manual_seed(2026 + epoch)
            ).split(64):
                past = history(h[ix])
                if variant == "outcome_only":
                    loss = F.binary_cross_entropy_with_logits(net(x[ix], past)[0], y[ix])
                else:
                    loss = net.loss(x[ix], past, y[ix], b[ix])
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.eval()
            val, _ = predict(splits[1])
            loss = log_loss(splits[1][2], val)
            if loss < best:
                best, best_epoch, weights = loss, epoch + 1, copy.deepcopy(net.state_dict())
        net.load_state_dict(weights)
        p, balances = predict(splits[2])
        label, balance = splits[2][2:]

        def metrics(truth, pred):
            return {
                "log_loss": log_loss(truth, pred),
                "accuracy": accuracy_score(truth, pred >= 0.5),
                "auc": roc_auc_score(truth, pred),
            }

        variants[variant] = {
            "epoch": best_epoch,
            "validation_outcome_logloss": best,
            "outcome": metrics(label, p),
            "economy_balance": metrics(balance, balances) if variant != "outcome_only" else None,
        }
    if train_graph:
        variants["no_graph_edges"] = variants.pop("no_developer_edges")
    return {
        "record": 62,
        "source": "https://www.sciencedirect.com/science/article/pii/S0306457324003698",
        "fixture_archive": f"https://github.com/Fire-Phoenixs/kpl-bp-dataset/tree/{REV}",
        "fixture_sha256": BATTLES,
        "player_sha256": PLAYERS,
        **meta,
        "train_validation_test": [len(t[0]) for t in splits],
        "seed": 114,
        "balance_definition": "Final absolute gold difference divided by the richer team's gold at most 0.10; gold is a label only.",
        "timeline": "All player histories use only earlier dates. Through 2024 for training, 2025 for validation, 2026 held out. The developer guide is a retrospective 2026-12-06 snapshot, not a time-varying historical graph.",
        "limits": "The publisher preview describes joint prediction, variational player strength and two graphs. The article's original two game extracts, developer edge types/weights, sequence similarity and thresholds, contrastive sampling/temperature, conditional prior, original balance label and objective coefficients are unavailable. The experiment measures these stated mechanisms using local choices.",
        "comparisons": variants,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("battles", type=Path)
    parser.add_argument("players", type=Path)
    parser.add_argument("--graph", type=Path, default=Path(__file__).with_name("hok-graph.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(evaluate(args.battles, args.players, args.graph), indent=2) + "\n",
        encoding="utf-8",
    )
