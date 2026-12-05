"""Replay published PUBG ratings on chronological solo and duo matches (records 95, 126, 133)."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from pubg_ratings import replay

SOLO = [
    "experience",
    "kd",
    "kills_per_damage",
    "survival",
    "walking",
    "riding",
    "walking_per_second",
    "riding_per_second",
    "rank_percent",
]
DUO = [
    "experience",
    "kd",
    "damage",
    "dbno",
    "assists",
    "survival",
    "walking",
    "riding",
    "rank_percent",
    "win_rate",
]


@njit
def histories(player, place, field, stats, size):
    state = np.zeros((player.max() + 1, 11))
    cols = 9 if size == 1 else 10
    features = np.zeros((len(player), cols), dtype=np.float32)
    previous = np.zeros(len(player), dtype=np.float32)
    for i, p in enumerate(player):
        n, k, damage, dbno, assists, survival, walking, riding, rank, wins, last = state[p]
        previous[i] = -last if n else -field[i] / 2
        if n:
            features[i, 0] = n
            features[i, 1] = k / max(n - wins, 1.0)
            if size == 1:
                features[i, 2] = k / max(damage, 1.0)
                features[i, 3] = survival / n
                features[i, 4] = walking / n
                features[i, 5] = riding / n
                features[i, 6] = walking / max(survival, 1.0)
                features[i, 7] = riding / max(survival, 1.0)
            else:
                features[i, 2] = damage / n
                features[i, 3] = dbno / n
                features[i, 4] = assists / n
                features[i, 5] = survival / n
                features[i, 6] = walking / n
                features[i, 7] = riding / n
                features[i, 9] = wins / n
            features[i, 8] = -rank / n
        elif size == 1:
            features[i, 8] = -100.0
        state[p, 0] += 1
        state[p, 1:8] += stats[i]
        state[p, 8] += 100.0 * place[i] / field[i]
        state[p, 9] += place[i] == 1
        state[p, 10] = place[i]
    return features, previous, state[:, 0].copy(), state[:, 9].copy()


@njit
def metrics(starts, places, scores):
    out = np.empty((len(starts) - 1, 3))
    np.random.seed(414)
    for g in range(len(out)):
        a, b = starts[g], starts[g + 1]
        n = b - a
        shuffled = np.random.permutation(n)
        order = shuffled[np.argsort(-scores[a:b][shuffled], kind="mergesort")]
        rank_order = np.argsort(places[a:b])
        rank = np.empty(n)
        i = 0
        while i < n:
            j = i + 1
            while j < n and places[a + rank_order[j]] == places[a + rank_order[i]]:
                j += 1
            rank[rank_order[i:j]] = (1 + i + j) / 2
            i = j
        discount = 1 / np.log2(2 + np.arange(n))
        errors = np.abs(np.arange(1, n + 1) - rank[order])
        gain = 1 / (1 + errors)
        dcg = np.sum(discount * gain)
        out[g, 0] = dcg / discount.sum()
        out[g, 1] = errors.mean()
        out[g, 2] = dcg / np.sum(discount * np.sort(gain)[::-1])
    return out


def select_games(players, starts, count, criterion, top):
    candidates = np.flatnonzero(count > 10)
    best = candidates[np.argsort(-criterion[candidates], kind="stable")[:top]]

    def games(ids, cap):
        target = np.zeros(len(count), dtype=bool)
        target[ids] = True
        flat = players.ravel()
        # Pre-match appearance order; a retrospective group never enters the predictor.
        pos = np.flatnonzero(target[flat])
        seen = pd.Series(flat[pos]).groupby(flat[pos], sort=False).cumcount().to_numpy()
        team_rows = pos[seen < cap] // players.shape[1]
        return np.unique(np.searchsorted(starts[1:], team_rows, side="right"))

    frequent = np.flatnonzero(count > 100)
    return {
        "all": np.arange(len(starts) - 1),
        "best": games(best, 10),
        "frequent": games(frequent, 100),
    }


def evaluate(cache, size):
    df = pd.read_parquet(cache / f"cohort-{size}.parquet").sort_values(["game", "team", "player"])
    players = df.player.to_numpy().copy()
    teams = players.reshape(-1, size)
    game = df.game.to_numpy()[::size].copy()
    starts = np.r_[0, np.flatnonzero(np.diff(game)) + 1, len(game)]
    if np.min(np.diff(starts)) < 2 or len(starts) - 1 != df.game.nunique():
        raise ValueError("unsorted or incomplete match blocks")
    if np.any(df.team.to_numpy().reshape(-1, size) != df.team.to_numpy()[::size, None]):
        raise ValueError("split team")
    places = df.place.to_numpy()[::size].copy()
    cols = ["kills", "damage", "dbno", "assists", "survival", "walking", "riding"]
    stats = df[cols].to_numpy(copy=True)
    if not np.isfinite(stats).all():
        raise ValueError("missing telemetry in cohort")
    x, previous, count, wins = histories(
        players, df.place.to_numpy(), df.field.to_numpy(), stats, size
    )
    del df, stats
    names = SOLO if size == 1 else DUO
    scores = {}
    modes = ["sum"] if size == 1 else ["sum", "max", "min"]
    for m, mode in enumerate(modes):
        for j, name in enumerate(["elo", "glicko", "trueskill"]):
            raw, final = replay(
                players,
                places,
                starts,
                m,
                j,
                size,
                0.833 if size == 2 else 25 / 300,
                4.16 if size == 2 else 25 / 6,
            )
            scores[f"{name}_{mode}"] = metrics(starts, places, raw)
            if j == 2 and m == 0:
                final_ts = final
            print(size, name, mode, flush=True)
        past = previous.reshape(-1, size)
        pred = [np.sum, np.max, np.min][m](past, axis=1)
        scores[f"previous_{mode}"] = metrics(starts, places, pred)
    for i, name in enumerate(names):
        scores[name] = metrics(starts, places, x[:, i].reshape(-1, size).max(1))
    if size == 2:
        from pubg_ordinal import hybrids

        preds, fits = hybrids(x, df_place=places, starts=starts)
        hybrid_scores = {key: metrics(starts, places, pred) for key, pred in preds.items()}
    else:
        fits = {}
    scores["random_tie_baseline"] = metrics(starts, places, np.zeros(len(places)))
    groups = {}
    for entry, criterion, top in (
        [(133, wins / np.maximum(count, 1), 500)]
        if size == 1
        else [(95, final_ts, 50), (126, final_ts, 1000)]
    ):
        ix = select_games(teams, starts, count, criterion, top)
        groups[str(entry)] = {}
        for name, ids in ix.items():
            groups[str(entry)][name] = {
                "games": len(ids),
                "metrics": {
                    k: dict(
                        zip(
                            (
                                "extended_ndcg",
                                "mean_absolute_rank_error",
                                "ndcg_with_sorted_observed_gains",
                            ),
                            vals[ids].mean(0),
                        )
                    )
                    for k, vals in scores.items()
                }
                if len(ids)
                else {},
            }
            if entry == 95:
                heldout = ids[ids >= fits[0]["train_matches"]]
                all_methods = {**scores, **hybrid_scores}
                groups[str(entry)][name]["forward_test"] = {
                    "games": len(heldout),
                    "extended_ndcg": {
                        k: float(v[heldout, 0].mean()) for k, v in all_methods.items()
                    }
                    if len(heldout)
                    else {},
                }
    return {
        "party_size": size,
        "games": len(starts) - 1,
        "players": len(count),
        "player_rows": len(players),
        "players_over_100_games": int(np.sum(count > 100)),
        "population": groups,
        "ordinal_fits": fits,
        "assumptions": "Rank within complete teams, midrank for tied observed finishes, seeded common random tie-break for forecasts. Each eligible match contributes once per cohort. A win proxies survival for cumulative deaths. Top group selection is retrospective and is used only for reporting.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("size", type=int, choices=(1, 2))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(
        json.dumps(evaluate(args.cache, args.size), indent=2, allow_nan=False) + "\n",
        encoding="utf8",
        newline="\n",
    )
