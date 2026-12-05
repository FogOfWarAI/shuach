"""Train CHAMP's ordered DAWN with the signed NED objective and encoder ablations."""

import argparse
import copy
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from gcn_author import DATA_SHA
from torch import nn
from torch.nn import functional as F

from gamematch.models.omninet import OwO, masked_mean

ROLES = ("top", "jng", "mid", "bot", "sup")
DOMAINS = ("regular season", "playoffs", "interregional tournament")
STEPS = 5


def ned(logits, outcomes, gold):
    alpha = (gold[:, 0] - gold[:, 1]) / gold.max(dim=1).values
    return -(
        alpha * outcomes * F.logsigmoid(logits)
        + (1 - alpha) * (1 - outcomes) * F.logsigmoid(-logits)
    ).mean()


def data(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DATA_SHA:
        raise ValueError("expected October 16 Oracle's Elixir snapshot")
    cols = [
        "gameid",
        "date",
        "player",
        "team",
        "side",
        "league",
        "playoffs",
        "position",
        "kills",
        "deaths",
        "assists",
        "totalgold",
        "result",
    ]
    source = pd.read_csv(path, usecols=cols).dropna()
    source = source[source.position.isin(ROLES)].assign(day=lambda x: x.date.str[:10])
    histories = defaultdict(list)
    outputs = []
    for day, daily in source.groupby("day", sort=True):
        pending = []
        for _, game in daily.groupby("gameid", sort=False):
            if len(game) != 10 or game.player.nunique() != 10:
                continue
            game = game.assign(slot=game.position.map(ROLES.index)).sort_values(["side", "slot"])
            if any(tuple(t.position) != ROLES for _, t in game.groupby("side")) or set(
                game.side
            ) != {"Blue", "Red"}:
                continue
            sides = game.groupby("side").totalgold.sum().to_numpy()
            if (
                min(sides) <= 0
                or game.groupby("side").result.nunique().max() != 1
                or game.result.nunique() != 2
            ):
                continue
            domain = (
                2 if game.league.iloc[0] in ("WCS", "MSC", "EM") else int(game.playoffs.iloc[0])
            )
            h, long, mask = [], [], []
            for row in game.itertuples(index=False):
                prior = histories[row.player]
                feats = []
                for past_domain, role, team, past_day, k, d, a, gold, win in prior[-STEPS:]:
                    age = (pd.Timestamp(day) - past_day).days
                    feats.append(
                        [
                            np.log1p(k),
                            np.log1p(d),
                            np.log1p(a),
                            gold / 10000,
                            win,
                            *np.eye(3)[past_domain],
                            float(role == row.position),
                            float(past_domain == domain),
                            np.log1p(age) / 5,
                        ]
                    )
                mask.append([True] * len(feats) + [False] * (STEPS - len(feats)))
                h.append(feats + [[0.0] * 11] * (STEPS - len(feats)))
                views = []
                for group in (0, 1, 2, None):
                    events = [v for v in prior if group is None or v[0] == group]
                    # Per-mode and global activity, form and experience in the current team.
                    views.extend(
                        [
                            np.log1p(len(events)) / 4,
                            np.mean([v[-1] for v in events]) if events else 0.5,
                            np.mean([v[-1] for v in events[-5:]]) if events else 0.5,
                            np.mean([v[2] == row.team for v in events]) if events else 0.0,
                        ]
                    )
                long.append(views)
                pending.append(
                    (
                        row.player,
                        (
                            domain,
                            row.position,
                            row.team,
                            pd.Timestamp(day),
                            row.kills,
                            row.deaths,
                            row.assists,
                            row.totalgold,
                            row.result,
                        ),
                    )
                )
            outputs.append((day, h, long, mask, domain, game.result.iloc[0], sides))
        for name, event in pending:
            histories[name].append(event)
    dates, h, s, m, d, y, gold = zip(*outputs)
    return np.asarray(dates), (
        torch.from_numpy(np.asarray(h, dtype=np.float32)).reshape(-1, 2, 5, STEPS, 11),
        torch.from_numpy(np.asarray(s, dtype=np.float32)).reshape(-1, 2, 5, 16),
        torch.from_numpy(np.asarray(m)).reshape(-1, 2, 5, STEPS),
        torch.tensor(d),
        torch.from_numpy(np.asarray(y, dtype=np.float32)),
        torch.from_numpy(np.asarray(gold, dtype=np.float32)),
    )


class PlainEncoder(nn.Module):
    """Remove domain input to a single encoder, preserving the shared head dimensions."""

    def __init__(self, core, context):
        super().__init__()
        self.core, self.context = core, context

    def forward(self, x, valid=None):
        base = x[:, : -self.context]
        if valid is None:
            encoded = self.core(base)
            pad = torch.zeros_like(x[:, -self.context :])
        else:
            mask = valid[:, : -self.context]
            encoded = self.core(base, mask)
            # Extra positions reproduce the plain encoder's mean under OwO's outer pooling.
            pad = masked_mean(encoded, mask)[:, None].expand(-1, self.context, -1)
        return torch.cat((encoded, pad), dim=1)


def evaluate(path, limits=(512, 64, 512), variants=None):
    dates, ts = data(path)
    h, s, valid, domain, y, gold = ts
    older = np.flatnonzero(dates < "2020-08-01")
    unique_dates = sorted(set(dates[older]))
    validation_start = dates[older[int(0.95 * len(older))]]

    def select(indices, n):
        return torch.as_tensor(
            indices[np.linspace(0, len(indices) - 1, min(n, len(indices)), dtype=int)]
        )

    train = select(np.flatnonzero(dates < validation_start), limits[0])
    val = select(np.flatnonzero((dates >= validation_start) & (dates < "2020-08-01")), limits[1])
    test = select(np.flatnonzero(dates >= "2020-08-01"), limits[2])
    if not unique_dates or set(train.tolist()) & set(val.tolist()):
        raise RuntimeError("overlap in chronological training and validation")
    mode_attr = torch.column_stack(
        [
            torch.arange(3).eq(1).float(),
            torch.arange(3).eq(2).float(),
            torch.bincount(domain[train], minlength=3) / len(train),
        ]
    )

    def score(p, ids):
        return {
            "count": len(ids),
            "accuracy": float(((p >= 0.5) == y[ids].bool()).float().mean()),
            "rmse": float(((p - y[ids]).square().mean()).sqrt()),
            "mean_probability": float(p.mean()),
        }

    modes = {}
    torch.set_num_threads(2)
    for variant in variants or (
        "dawn_ned",
        "dawn_bce",
        "without_dake",
        "without_datoe",
        "without_dasoe",
        "without_dapoe",
    ):
        torch.manual_seed(74)
        has_domain = variant != "without_dake"
        net = OwO(
            11,
            16,
            team_size=5,
            history_length=STEPS,
            width=12,
            heads=2,
            layers=2,
            dropout=0.05,
            classes=1,
            domains=3 if has_domain else 0,
            domain_features=3,
            context_tokens=2,
            ordered_slots=True,
        )
        trimmed = {
            "without_datoe": ("toe", 2),
            "without_dasoe": ("soe", 2),
            "without_dapoe": ("poe", 1),
        }.get(variant)
        if trimmed:
            name, tail = trimmed
            setattr(net, name, PlainEncoder(getattr(net, name), tail))
        optimizer = torch.optim.Adam(net.parameters(), lr=0.001)

        def logits(ix):
            return net(
                h[ix],
                s[ix],
                valid[ix],
                domain[ix] if has_domain else None,
                mode_attr[domain[ix]] if has_domain else None,
            ).flatten()

        best = float("inf")
        for epoch in range(3):
            net.train()
            for ix in train[
                torch.randperm(len(train), generator=torch.Generator().manual_seed(2026 + epoch))
            ].split(16):
                pred = logits(ix)
                loss = (
                    F.binary_cross_entropy_with_logits(pred, y[ix])
                    if variant == "dawn_bce"
                    else ned(pred, y[ix], gold[ix])
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            net.eval()
            with torch.inference_mode():
                pv = torch.cat([logits(ix).sigmoid() for ix in val.split(16)])
                criterion = score(pv, val)["rmse"]
                if criterion < best:
                    best = criterion
                    kept = copy.deepcopy(net.state_dict())
                    best_epoch = epoch + 1
        net.load_state_dict(kept)
        with torch.inference_mode():
            p = torch.cat([logits(ix).sigmoid() for ix in test.split(16)])
        modes[variant] = {
            "selected_epoch": best_epoch,
            "validation_rmse": best,
            "test": score(p, test),
            "by_domain": {
                name: score(p[domain[test] == i], test[domain[test] == i])
                for i, name in enumerate(DOMAINS)
                if (domain[test] == i).any()
            },
        }
    negative = ((gold[train, 0] < gold[train, 1]) & y[train].bool()).sum().item()
    return {
        "record": 7,
        "paper": "https://arxiv.org/html/2609.04870v1",
        "input_sha256": DATA_SHA,
        "domains": DOMAINS,
        "rows_read": len(y),
        "usable_older_until": str(validation_start),
        "test_start": "2020-08-01",
        "games": [len(train), len(val), len(test)],
        "negative_positive_class_weights": negative,
        "seed": 74,
        "protocol": "Equations 3–11: interleaved pre-day short-term history, per-domain/global historical statistics, DAKE, three ordered-slot OmniNets, single logit and literal signed NED. Current-game gold appears only in the training loss. Validation RMSE selects among three epochs. One supervised example per observed match.",
        "limits": "Professional tournament stages proxy the three industrial queue modes. Shorter histories and smaller PyTorch widths, no original A/B assignments. Published signed NED can weight a blue win negatively when blue earned less gold. The BCE variant measures this choice without silently changing the formula.",
        "comparisons": modes,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("oracle", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(evaluate(args.oracle), indent=2) + "\n", encoding="utf-8")
