"""Test aggregation on the cited LoL collection and a candidate CS:GO public release."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pubg_rank import select_games
from pubg_ratings import replay
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_lol(path):
    expected = "991bb626c4fa584f291715755991fdc3f717b1f2de6ccab5a1aaa7cfec310eca"
    if digest(path) != expected:
        raise ValueError("unexpected Harvard Dataverse 3036290 file")
    df = pd.read_csv(path, header=None, usecols=[0, 1, 2, 7, 11])
    df.columns = ["player", "game", "date", "team", "win"]
    return df, {"source": "https://doi.org/10.7910/DVN/B0GRWX", "csv_sha256": expected}


def read_csgo(directory):
    result_path = directory / "csgo-results.zip"
    stats_path = directory / "csgo-players.zip"
    result = pd.read_csv(result_path)
    fields = [
        "player_id",
        "match_id",
        "team",
        "kills",
        "deaths",
        "hs",
        "assists",
        "flash_assists",
        "adr",
    ]
    stats = pd.read_csv(stats_path, usecols=fields)
    result = result[["date", "match_id", "team_1", "team_2", "match_winner"]].drop_duplicates()
    result = result[result.match_winner.isin([1, 2])]
    df = stats.merge(result, on="match_id", validate="many_to_one")
    df = df[(df.team == df.team_1) | (df.team == df.team_2)].copy()
    df["win"] = ((df.team == df.team_1) == (df.match_winner == 1)).astype(int)
    return df.rename(columns={"match_id": "game", "player_id": "player"}), {
        "source": "https://www.kaggle.com/datasets/mateusdmachado/csgo-professional-matches",
        "archive_sha256": {p.name: digest(p) for p in [result_path, stats_path]},
        "unit": "series; same-day ties ordered by match_id; paper does not give a dataset slug",
    }


def behaviour(df, groups):
    df = df.copy()
    df["n"] = 1.0
    fields = ["n", "win", "kills", "deaths", "hs", "assists", "flash_assists", "adr"]
    # Same-day fixtures cannot influence behavioural predictors.
    sums = df.groupby(["player", "date"])[fields].sum()
    past = sums.groupby(level=0).cumsum() - sums
    raw = df[["player", "date"]].join(past, on=["player", "date"])[fields].to_numpy()
    n = np.maximum(raw[:, 0], 1.0)
    x = np.c_[
        raw[:, 0],
        raw[:, 1] / n,
        raw[:, 2] / np.maximum(raw[:, 3], 1),
        raw[:, 4] / n,
        raw[:, 5] / n,
        raw[:, 6] / n,
        raw[:, 7] / n,
    ]
    win = df.win.to_numpy()[::10]
    first_day = df.date.to_numpy()[::10]
    days = np.unique(first_day)
    cuts = days[np.linspace(0, len(days) - 1, 7, dtype=int)]
    preds = {
        name: np.full(len(win), np.nan) for name in ["unweighted", "table_ii", "trained_logistic"]
    }
    folds = []
    for i in range(1, 6):
        train = first_day < cuts[i]
        test = (first_day >= cuts[i]) & ((first_day < cuts[i + 1]) if i < 5 else True)
        scaler = StandardScaler().fit(x[np.repeat(train, 10)])
        z = scaler.transform(x)
        skill = z[:, [6, 2, 3, 1]] @ np.array([0.387052, 0.270683, 0.183797, 0.158467])
        support = z[:, [4, 5]] @ np.array([0.669590, 0.330410])
        feats = np.c_[skill, z[:, 0], support]
        m = LogisticRegression().fit(
            feats[np.repeat(train, 10)], df.win.to_numpy()[np.repeat(train, 10)]
        )
        for k, p in (
            ("unweighted", z.sum(1)),
            ("table_ii", feats @ np.array([0.552309, 0.276699, 0.170992])),
            ("trained_logistic", m.decision_function(feats)),
        ):
            scores = p.reshape(-1, 2, 5).max(2)
            preds[k][test] = (scores[:, 0] - scores[:, 1])[test]
        folds.append(
            {
                "train_games": int(train.sum()),
                "test_games": int(test.sum()),
                "coef": m.coef_[0].tolist(),
            }
        )
    return {
        "folds": folds,
        "accuracy_by_group": {
            group: {k: acc(v[ix], win[ix]) for k, v in preds.items()}
            for group, ix in groups.items()
        },
        "caveat": "ADR is average damage per round; source headshot counts and assists are available. Authors' merged series IDs and definitions for weighting rounds across maps are unknown.",
    }


def acc(score, label):
    ok = np.isfinite(score)
    if not ok.any():
        return {"games": 0, "accuracy": None}
    v = score[ok]
    y = label[ok]
    return {
        "games": int(len(v)),
        "accuracy": float(np.mean(np.where(v == 0, 0.5, (v > 0) == y))),
        "tied_forecasts": int(np.sum(v == 0)),
    }


def evaluate(df, meta, limit, behav=False):
    df = df.dropna(subset=["player", "game", "date", "team", "win"]).drop_duplicates(
        ["game", "player"]
    )
    teams = df.groupby(["game", "team"]).agg(
        n=("player", "size"), labels=("win", "nunique"), won=("win", "first")
    )
    complete = teams[(teams.n == 5) & (teams.labels == 1)].groupby("game").won.agg(["size", "sum"])
    valid = complete.index[(complete["size"] == 2) & (complete["sum"] == 1)]
    good = df[df.game.isin(valid)].sort_values(["date", "game", "team", "player"])
    games = good[["date", "game"]].drop_duplicates("game").iloc[:limit].game
    df = good[good.game.isin(games)]
    if len(df) != 10 * len(games) or not (df.game.to_numpy()[::10] == games).all():
        raise ValueError("misaligned team rosters")
    players, pids = pd.factorize(df.player, sort=True)
    players = players.astype(np.int32)
    count = np.bincount(players)
    win = df.win.to_numpy(dtype=int)[::10]
    place = (2 - df.win.to_numpy()[::5]).astype(np.int32)
    starts = np.arange(0, len(place) + 1, 2)
    scores = {}
    previous = np.full(len(pids), -1.0)
    prev = np.zeros(len(players))
    for j, ids in enumerate(players.reshape(-1, 10)):
        prev[j * 10 : j * 10 + 10] = np.where(previous[ids] < 0, -1.5, -previous[ids])
        previous[ids] = np.repeat(place[j * 2 : j * 2 + 2], 5)
    for m, mode in enumerate(["sum", "max", "min"]):
        for j, name in enumerate(["elo", "glicko", "trueskill"]):
            pred, final = replay(players, place, starts, m, j, 5, 0.833)
            a, b = pred.reshape(-1, 2).T
            scores[name + "_" + mode] = a - b
            if j == 2 and m == 0:
                reference = final
        ag = [np.sum, np.max, np.min][m](prev.reshape(-1, 2, 5), axis=2)
        scores["previous_" + mode] = ag[:, 0] - ag[:, 1]

    def groups(k):
        return select_games(players.reshape(-1, 5), starts, count, reference, k)

    metrics = {
        g: {k: acc(v[ix], win[ix]) for k, v in scores.items()} for g, ix in groups(1000).items()
    }
    return {
        **meta,
        "eligible_matches": len(valid),
        "matches": len(games),
        "players": len(pids),
        "record_126": metrics,
        "record_95": behaviour(df, groups(50)) if behav else None,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lol", type=Path)
    p.add_argument("csgo", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    report = {}
    for name, reader, path, size in (
        ("lol", read_lol, a.lol, 52000),
        ("csgo", read_csgo, a.csgo, 26000),
    ):
        df, meta = reader(path)
        report[name] = evaluate(df, meta, size)
        if name == "csgo":
            subset = evaluate(df, meta, 20000, behav=True)
            report[name]["record_95"] = {
                "matches": subset["matches"],
                "players": subset["players"],
                **subset["record_95"],
            }
    a.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n"
    )
