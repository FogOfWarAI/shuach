"""Three Dehpanah et al. experiments on a contiguous public PUBG shard prefix."""

import argparse
import hashlib
import io
import json
import struct
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import ndcg_score

from gamematch.models.behavioral import BehavioralRating

SOURCE = "https://api.kaggle.com/v1/datasets/download/skihikingkevin/pubg-match-deaths/aggregate%2Fagg_match_stats_0.csv"


def load_games(path):
    raw = path.read_bytes()
    name, extra = struct.unpack_from("<HH", raw, 26)
    buf = zlib.decompressobj(-15).decompress(raw[30 + name + extra :])
    data = pd.read_csv(io.BytesIO(buf[: buf.rfind(b"\n") + 1]))
    data = data[data.match_id != data.match_id.iloc[-1]].dropna()
    return data.sort_values(["date", "match_id", "team_id", "player_name"])


def profiles(frame):
    # Accumulate only completed matches. All unseen players start with zero features.
    totals = defaultdict(lambda: np.zeros(11))
    solo_names = [
        "experience",
        "kill_to_death",
        "kills_to_damage",
        "survival",
        "walking",
        "riding",
        "walking_velocity",
        "riding_velocity",
        "rank_ratio",
    ]
    duo_names = [
        "experience",
        "kills",
        "damage",
        "dbno",
        "assists",
        "survival",
        "walking",
        "riding",
        "rank_ratio",
        "win_rate",
    ]
    solo = []
    duo = []
    for _, game in frame.groupby(["date", "match_id"], sort=False):
        party = game.party_size.iat[0]
        if party not in (1, 2) or game.player_name.duplicated().any():
            continue
        game = game[game.groupby("team_id").team_id.transform("size") == party]
        if game.team_id.nunique() < 2:
            continue
        rows = []
        for row in game.itertuples():
            key = (party, row.player_name)
            n, k, dmg, dbno, assist, t, w, r, rank, wins, deaths = totals[key]

            def ratio(x, y):
                return x / y if y else 0.0

            if party == 1:
                feature = [
                    n,
                    ratio(k, deaths),
                    ratio(k, dmg),
                    ratio(t, n),
                    ratio(w, n),
                    ratio(r, n),
                    ratio(w, t),
                    ratio(r, t),
                    ratio(rank, n),
                ]
            else:
                feature = [n] + [ratio(x, n) for x in (k, dmg, dbno, assist, t, w, r, rank, wins)]
            rows.append((row.team_id, row.team_placement, row.player_name, feature))
            previous = totals[key]
            pct = 1 - (row.team_placement - 1) / max(1, row.game_size - 1)
            previous += [
                1,
                row.player_kills,
                row.player_dmg,
                row.player_dbno,
                row.player_assists,
                row.player_survive_time,
                row.player_dist_walk,
                row.player_dist_ride,
                pct,
                row.team_placement == 1,
                row.team_placement != 1,
            ]
        (solo if party == 1 else duo).append(rows)
    return (solo_names, solo), (duo_names, duo)


def ndcg(ranks, score):
    # Linear relevance gives the winner the largest gain. Tied predictions are averaged.
    relevance = np.max(ranks) + 1 - np.array(ranks)
    return float(ndcg_score(relevance[None, :], np.array(score)[None, :]))


def evaluate(path):
    (solo_names, solo), (duo_names, duo) = profiles(load_games(path))
    solo_scores = [[] for _ in solo_names]
    repeat = 0
    for rows in solo:
        feat = np.array([r[3] for r in rows])
        repeat += int((feat[:, 0] > 0).sum())
        for col, acc in enumerate(solo_scores):
            acc.append(ndcg([r[1] for r in rows], feat[:, col]))
    cut = int(0.7 * len(duo))
    train = [r for game in duo[:cut] for r in game]
    model = BehavioralRating().fit([r[3] for r in train], [r[1] == 1 for r in train])
    behavior = defaultdict(list)
    aggregation = defaultdict(list)
    engines = {name: defaultdict(lambda: 1500.0) for name in ["sum", "max", "min"]}
    for index, rows in enumerate(duo):
        teams = {}
        for t, place, player, feature in rows:
            teams.setdefault(t, []).append((player, place, feature))
        groups = list(teams.values())
        places = np.array([g[0][1] for g in groups])
        if index >= cut:
            x = np.array([p[2] for group in groups for p in group])
            for name, method in [("equal", "sum"), ("binary_weighted", "weighted")] + list(
                zip(duo_names, range(len(duo_names)))
            ):
                team = model.scores(x, method=method).reshape(-1, 2).max(axis=1)
                behavior[name].append(ndcg(places, team))
        # Eq. 1–4 of the team aggregation paper. Normalize pairwise expected/observed scores
        # by the number of unordered teams, then allocate each change by player rating share.
        team_count = len(groups)
        pairs = team_count * (team_count - 1) / 2
        observed = (
            (places[:, None] < places[None, :]).sum(axis=1)
            + 0.5 * ((places[:, None] == places[None, :]).sum(axis=1) - 1)
        ) / pairs
        for name, engine in engines.items():
            individual = np.array([[engine[p[0]] for p in g] for g in groups])
            team = {"sum": np.sum, "max": np.max, "min": np.min}[name](individual, axis=1)
            aggregation[name].append(ndcg(places, team))
            expected = (expit((team[:, None] - team[None, :]) / 400).sum(axis=1) - 0.5) / pairs
            change = 10 * (observed - expected)
            for group, ratings, delta in zip(groups, individual, change):
                for (player, _, _), weight in zip(group, ratings / ratings.sum()):
                    engine[player] += delta * weight
    return {
        "data": SOURCE,
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "solo": {
            "matches": len(solo),
            "prior_profile_rows": repeat,
            "ndcg": dict(zip(solo_names, [np.mean(x) for x in solo_scores])),
        },
        "duo": {
            "matches": len(duo),
            "trained_weight_matches": cut,
            "future_matches": len(duo) - cut,
            "behavior_ndcg": {k: np.mean(v) for k, v in behavior.items()},
            "elo_aggregation_ndcg_all": {k: np.mean(v) for k, v in aggregation.items()},
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prefix", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(json.dumps(evaluate(args.prefix), indent=2) + "\n", encoding="utf-8")
