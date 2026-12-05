"""Independent seven-region Challenger replay for calibration, skill and role preference."""

import argparse
import copy
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, mean_absolute_error

from gamematch.models.ratings import TeamElo
from gamematch.models.role_preference import RolePreference
from gamematch.models.skill import make_skill_model

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "pandaskill"))
from minute_calibration import evaluate_design  # noqa: E402

REGIONS = ("BR1", "EUN1", "EUW1", "KR", "LA1", "NA1", "OC1")
NUMERIC = [
    "totalGold",
    "xp",
    "championKills",
    "deaths",
    "assists",
    "minionsKilled",
    "jungleMinionsKilled",
    "wardsPlaced",
]
SOURCE = (
    "https://github.com/szhan/game-on/tree/fe9c411a296a29c76c580d1a5a138fb30bc82dae/example_data"
)


def selected_role(t):
    if t["lane"] in ("TOP", "MIDDLE", "JUNGLE"):
        return t["lane"]
    if t["lane"] == "BOTTOM":
        return {"DUO_CARRY": "ADC", "DUO_SUPPORT": "SUP"}.get(t["role"])
    return None


def position_valid(xy, role):
    # One consecutive 15-minute trace; remove fountain/respawn coordinates
    # before checking whether a laner spent at least three minutes on its lane.
    if not np.isfinite(xy).all() or len(np.unique(xy, axis=0)) < 3:
        return False
    x, y = xy.T
    field = (x + y > 4000) & (x + y < 25000)
    if role == "JUNGLE":
        return bool(field.sum() >= 3)
    if role == "TOP":
        lane = y - x > 4300
    elif role == "MIDDLE":
        lane = np.abs(y - x) < 2200
    elif role in ("ADC", "SUP"):
        lane = x - y > 4300
    else:
        return False
    return bool((lane & field).sum() >= 3)


def read(root):
    games = []
    hashes = {}
    for reg in REGIONS:
        (end,) = root.glob(f"challengers-endpoints-{reg}-*.json")
        (ts,) = root.glob(f"challengers-timelines-{reg}-*.csv")
        for path in (end, ts):
            hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        f = pd.read_csv(ts)
        f["minute"] = (f.timestamp / 60000).round().astype(int)
        # A regular Riot frame can be followed by a final partial frame in the
        # same minute. Use the earliest complete observation for that minute.
        f = f.sort_values("timestamp").drop_duplicates(["gameId", "minute", "accountId"])
        groups = {k: g for k, g in f.groupby("gameId")}
        with end.open(encoding="utf8") as stream:
            for line in stream:
                gid, raw = line.split("\t", 1)
                game = json.loads(raw)
                if game["queueId"] != 420 or game["mapId"] != 11 or int(gid) not in groups:
                    continue
                rows = sorted(game["participants"], key=lambda u: (u["teamId"], u["participantId"]))
                if len(rows) != 10 or [u["teamId"] for u in rows] != [100] * 5 + [200] * 5:
                    continue
                key = {
                    u["participantId"]: u["player"]["accountId"]
                    for u in game["participantIdentities"]
                }
                ids = [key[u["participantId"]] for u in rows]
                if len(set(ids)) != 10:
                    continue
                trace = groups[int(gid)]
                indexed = trace.set_index(["minute", "accountId"])
                maxminute = min(int(game["gameDuration"] // 60), 30)
                if maxminute < 15:
                    continue
                ix = pd.MultiIndex.from_product(
                    [range(1, maxminute + 1), ids], names=["minute", "accountId"]
                )
                z = indexed.reindex(ix)
                if z[NUMERIC].isna().any().any():
                    continue
                shape = (maxminute, 10, -1)
                games.append(
                    dict(
                        reg=reg,
                        time=game["gameCreation"],
                        gid=int(gid),
                        fold=0 if reg in REGIONS[:4] else 1 if reg == "LA1" else 2,
                        ids=[(reg, v) for v in ids],
                        picks=[u["championId"] for u in rows],
                        y=int(rows[0]["stats"]["win"]),
                        role=[selected_role(u["timeline"]) for u in rows],
                        data=z[NUMERIC].to_numpy(np.float32).reshape(shape),
                        pos=z[["positionX", "positionY"]].to_numpy(np.float32).reshape(shape),
                    )
                )
    games.sort(key=lambda g: (g["time"], g["reg"], g["gid"]))
    return games, hashes


def calibration(games):
    champs = sorted({h for g in games if g["fold"] == 0 for h in g["picks"]})
    idx = {h: i for i, h in enumerate(champs)}
    designs = [[] for _ in range(3)]
    ys = [[] for _ in range(3)]
    for g in games:
        draft = np.zeros(2 * len(idx))
        for j, h in enumerate(g["picks"]):
            if h in idx:
                draft[(j // 5) * len(idx) + idx[h]] = 1
        for minute in range(1, len(g["data"]) + 1):
            t = g["data"][minute - 1, :, :3]
            delta = t[:5].sum(0) - t[5:].sum(0)
            designs[g["fold"]].append(np.r_[minute, delta, draft])
            ys[g["fold"]].append(g["y"])
    center = np.mean(designs[0], 0)
    sd = np.std(designs[0], 0).clip(0.05)
    splits = [
        (
            torch.tensor((np.asarray(X) - center) / sd, dtype=torch.float32),
            torch.tensor(y, dtype=torch.long),
        )
        for X, y in zip(designs, ys)
    ]
    return {
        "record": 146,
        "observations": [len(y) for y in ys],
        "distinct_champions_training": len(champs),
        "dimensions": len(center),
        "minutes": "every complete minute from 1 through min(30, game end)",
        "metrics": evaluate_design(splits, hidden=256),
        "inputs": "Game clock, actual blue-minus-red gold, experience and kills and side-specific champions. Full input frame uses only observations at the clock.",
    }


def roles(games):
    history = RolePreference()
    rows = []
    valid = 0
    for g in games:
        rs = g["role"]
        regular = all(
            set(rs[i : i + 5]) == {"TOP", "JUNGLE", "MIDDLE", "ADC", "SUP"} for i in (0, 5)
        )
        if regular:
            regular = all(position_valid(g["pos"][:15, i], v) for i, v in enumerate(rs))
        roster = list(zip(g["ids"], rs))
        if regular:
            valid += 1
            counts = [history.count(roster[i : i + 5]) for i in (0, 5)]
            # Short public histories are common. Keep their coverage visible
            # and compute an independent sensitivity using all observed roles.
            short = []
            for i in (0, 5):
                total = 0
                for who, role in roster[i : i + 5]:
                    freq = Counter(history.history[who])
                    if (
                        freq
                        and freq[role] == max(freq.values())
                        and list(freq.values()).count(freq[role]) == 1
                    ):
                        total += 1
                short.append(total)
            rows.append((counts, short, g["fold"], g["y"]))
        history.observe([(p, r) for p, r in roster if r is not None])
    result = {}
    for i, arm in enumerate(("ten_to_thirty", "available_prior_with_unknown_zero")):
        subset = [(v[i], v[2], v[3]) for v in rows if None not in v[i]]
        if not subset:
            result[arm] = {"eligible": 0}
            continue
        x, fold, y = map(np.asarray, zip(*subset))
        tr, te = fold == 0, fold == 2
        report = {"eligible": len(subset), "training": int(tr.sum()), "test": int(te.sum())}
        if tr.any() and te.any() and len(set(y[tr])) == 2:
            pred = LogisticRegression(C=1e6).fit(x[tr], y[tr])
            arms = {
                "paper_table3": expit(0.0721 + 0.1144 * x[te, 0] - 0.1076 * x[te, 1]),
                "refit": pred.predict_proba(x[te])[:, 1],
                "blue_frequency": np.full(te.sum(), y[tr].mean()),
            }
            report["metrics"] = {
                k: {
                    "logloss": log_loss(y[te], p, labels=[0, 1]),
                    "accuracy": accuracy_score(y[te], p >= 0.5),
                }
                for k, p in arms.items()
            }
        result[arm] = report
    return {
        "record": 209,
        "position_verified": valid,
        "arms": result,
        "position_filter": "Local three-minute lane occupancy and movement check on all ten observed minute 1-15 traces; original spatial thresholds and AFK adjudications undisclosed.",
    }


def quickskill(games):
    rating = TeamElo()
    appearances = defaultdict(list)
    for g in games:
        sides = [g["ids"][:5], g["ids"][5:]]
        rating.update(sides, 2 * g["y"])
        for i, k in enumerate(g["ids"]):
            appearances[k].append((g, i, rating.ratings[k]))
    rows = [[], [], []]
    for history in appearances.values():
        if len(history) < 10:
            continue
        g, i, baseline = history[0]
        rows[g["fold"]].append(
            (
                g["data"][:12, i],
                np.asarray(g["picks"]).reshape(2, 5)[:: (-1 if i >= 5 else 1)].copy(),
                baseline,
                history[9][2],
            )
        )
    raw = [list(zip(*v)) for v in rows]
    x = np.array(raw[0][0])
    mu = x.reshape(-1, x.shape[-1]).mean(0)
    sigma = x.reshape(-1, x.shape[-1]).std(0).clip(0.001)
    scale = np.std(raw[0][3]).clip(0.001)
    center = np.mean(raw[0][3])
    known = {h: i + 1 for i, h in enumerate(sorted({p for z in raw[0][1] for p in z.flatten()}))}
    splits = []
    for data, drafts, base, y in raw:
        X = torch.tensor((np.array(data) - mu) / sigma, dtype=torch.float32)
        C = torch.tensor(
            np.vectorize(lambda h: known.get(h, 0))(np.array(drafts)), dtype=torch.long
        )
        splits.append(
            (
                X,
                C,
                torch.ones(X.shape[:2], dtype=torch.bool),
                torch.tensor((np.array(y) - center) / scale, dtype=torch.float32),
            )
        )
    labels = raw[2][3]

    def score(p):
        return {
            "mae": mean_absolute_error(labels, p),
            "rmse": float(np.sqrt(np.mean((np.array(labels) - p) ** 2))),
        }

    arms = {
        "first_observed_elo": score(raw[2][2]),
        "training_mean": score(np.full(len(labels), center)),
    }
    torch.set_num_threads(2)
    for kind in ("mlp", "gru", "transformer", "mmrnet"):
        torch.manual_seed(118)
        net = make_skill_model(
            kind, x.shape[-1], len(known) + 1, dict(width=32, layers=2, dropout=0.1, heads=4)
        )
        opt = torch.optim.Adam(net.parameters(), lr=0.001)
        X, C, M, target = splits[0]
        best = np.inf
        for _ in range(25):
            net.train()
            for ix in torch.randperm(len(X)).split(32):
                opt.zero_grad()
                (net(X[ix], C[ix], M[ix]) - target[ix]).square().mean().backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                xv, cv, mv, yv = splits[1]
                loss = float((net(xv, cv, mv) - yv).square().mean())
                if loss < best:
                    best = loss
                    weights = copy.deepcopy(net.state_dict())
        net.load_state_dict(weights)
        with torch.no_grad():
            pred = net(*splits[2][:3]).numpy() * scale + center
        arms[kind] = score(pred)
    return {
        "record": 118,
        "players_by_split": [len(v) for v in rows],
        "K": 10,
        "first_game_minutes": 12,
        "metrics": arms,
        "scope": "First appearance in this Challenger sample, not new accounts. Future label is Shuach mean-team Elo after the tenth observed game, not production MMR. Region-disjoint player samples and one example per participant.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=("calibration", "roles", "quickskill"))
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    games, hashes = read(a.folder)
    result = {
        "source": SOURCE,
        "files": hashes,
        "usable_games": len(games),
        "regions": list(REGIONS),
        "split": "BR1/EUN1/EUW1/KR train; LA1 validation; NA1/OC1 test",
        **{"calibration": calibration, "roles": roles, "quickskill": quickskill}[a.method](games),
    }
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
