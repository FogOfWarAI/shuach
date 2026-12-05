"""Transfer published ideas to pre-match LoL forecasts and observed partner recurrence."""

import argparse
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "pandaskill"))
from replay import DIGESTS, read


def prior(frame, keys, fields):
    keys = [*keys, "day"]
    summed = frame.groupby(keys, sort=True)[fields].sum()
    hist = summed.groupby(level=list(range(len(keys) - 1))).cumsum() - summed
    return frame[keys].join(hist, on=keys)[fields].to_numpy()


def compare(x, y, days, designs, valid=None):
    train = days < "2024-01-01"
    test = days >= "2024-01-01"
    if valid is not None:
        train &= valid
        test &= valid
    baseline = np.repeat(y[train].mean(), test.sum())
    preds = {"training_rate": baseline}
    for name, cols in designs.items():
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300))
        model.fit(x[train][:, cols], y[train])
        preds[name] = model.predict_proba(x[test][:, cols])[:, 1]
    reference = list(designs)[0]
    _, day_idx = np.unique(days[test], return_inverse=True)
    rng = np.random.default_rng(140)
    weights = rng.multinomial(
        len(np.unique(day_idx)),
        np.ones(len(np.unique(day_idx))) / len(np.unique(day_idx)),
        size=1000,
    )
    sizes = np.bincount(day_idx)
    losses = {k: -(y[test] * np.log(p) + (1 - y[test]) * np.log1p(-p)) for k, p in preds.items()}
    metrics = {}
    for k, p in preds.items():
        delta = np.bincount(day_idx, weights=losses[k] - losses[reference])
        ci = np.quantile((weights @ delta) / (weights @ sizes), [0.025, 0.975])
        metrics[k] = {
            "log_loss": float(log_loss(y[test], p)),
            "auc": float(roc_auc_score(y[test], p)),
            "difference_vs_" + reference: float((losses[k] - losses[reference]).mean()),
            "paired_day_bootstrap_95ci": ci.tolist(),
        }
    return {
        "train": int(train.sum()),
        "test": int(test.sum()),
        "test_days": len(sizes),
        "metrics": metrics,
    }


def evaluate(path):
    df = read(path)
    df["day"] = df.date.str[:10]
    df["n"] = 1
    fields = [
        "n",
        "win",
        "player_kills",
        "player_assists",
        "player_deaths",
        "gold_earned",
        "wards_placed",
    ]
    hist = prior(df, ["player_id"], fields)
    rate = (hist[:, 1] + 2) / (hist[:, 0] + 4)
    perf = hist[:, 2:] / np.maximum(hist[:, :1], 1)
    # Role-specific career history, available before the match day.
    role = prior(df, ["player_id", "role"], fields)
    role_perf = role[:, 2:] / np.maximum(role[:, :1], 1)
    champ = prior(df, ["champion_name"], ["n", "win"])
    pick = prior(df, ["player_id", "champion_name"], ["n", "win"])
    stats = np.c_[
        rate,
        np.log1p(hist[:, 0]),
        perf,
        role_perf,
        (champ[:, 1] + 2) / (champ[:, 0] + 4),
        (pick[:, 1] + 2) / (pick[:, 0] + 4),
        np.log1p(pick[:, 0]),
    ]
    games = stats.reshape(-1, 2, 5, stats.shape[1])
    difference = games[:, 0].mean(1) - games[:, 1].mean(1)
    ids = df.player_id.to_numpy().reshape(-1, 2, 5)
    champs = df.champion_name.to_numpy().reshape(-1, 2, 5)
    day = df.day.to_numpy()[::10]
    win = df.win.to_numpy()[::10].astype(int)
    strength = rate.reshape(-1, 2, 5)
    # Use cross-fitted historic, per-player team residuals. Each block is one day.
    residual = {}
    pair_n = Counter()
    pair_w = Counter()
    all_pairs = {}
    pair_features = []
    pair_dates = []
    pair_keys = []
    predictions = []
    end = 0
    for date in np.unique(day):
        start = end
        end = np.searchsorted(day, date, side="right")
        rchanges = Counter()
        nchanges = Counter()
        cw = Counter()
        cn = Counter()
        for g in range(start, end):
            team_s = []
            team_pair = []
            expected = 1 / (1 + np.exp(-4 * (strength[g, 0].mean() - strength[g, 1].mean())))
            for side in range(2):
                y = win[g] if side == 0 else 1 - win[g]
                roster = ids[g, side]
                team_s.append(
                    np.mean(
                        [
                            residual.get(p, (0, 0))[0] / (5 + residual.get(p, (0, 0))[1])
                            for p in roster
                        ]
                    )
                )
                for p in roster:
                    rchanges[p] += y - (expected if side == 0 else 1 - expected)
                    nchanges[p] += 1
                synergy = []
                for a, b in combinations(range(5), 2):
                    ca, cb = sorted([champs[g, side, a], champs[g, side, b]])
                    key = (ca, cb)
                    synergy.append((pair_w[key] + 2) / (pair_n[key] + 4))
                    cn[key] += 1
                    cw[key] += y
                    players = tuple(sorted([roster[a], roster[b]]))
                    # Each pair contributes at most one example per day.
                    previous = all_pairs.setdefault(players, [])
                    if previous and previous[-1] == date:
                        continue
                    previous.append(date)
                    i, j = g * 10 + side * 5 + a, g * 10 + side * 5 + b
                    pair_features.append(
                        [
                            np.log1p(len(previous) - 1),
                            abs(rate[i] - rate[j]),
                            abs(perf[i, 0] - perf[j, 0]),
                            abs(perf[i, 1] - perf[j, 1]),
                            abs(perf[i, 3] - perf[j, 3]),
                            abs(perf[i, 4] - perf[j, 4]),
                        ]
                    )
                    pair_dates.append(date)
                    pair_keys.append(players)
                team_pair.append(np.mean(synergy))
            predictions.append([team_s[0] - team_s[1], team_pair[0] - team_pair[1]])
        for p in rchanges:
            total, n = residual.get(p, (0, 0))
            residual[p] = (total + rchanges[p], n + nchanges[p])
        pair_n.update(cn)
        pair_w.update(cw)
    x = np.c_[difference, predictions]
    comp = compare(
        x,
        win,
        day,
        {
            "player_history": [0, 1],
            "pooled_performance": list(range(7)),
            "role_history": list(range(12)),
            "champion_popularity": [0, 1, 12],
            "personal_pick_and_pair": [0, 1, 12, 13, 14, 16],
            "team_residual": [0, 1, 15],
        },
    )
    # Last 30 days of data and training examples whose targets cross the split are censored.
    frame = pd.DataFrame(
        {"key": pd.Series(pair_keys, dtype=object), "day": pd.to_datetime(pair_dates)}
    )
    future = frame.groupby("key", sort=False).day.shift(-1)
    y = ((future - frame.day).dt.days <= 30).to_numpy(dtype=int)
    complete = (frame.day + pd.Timedelta(days=30) <= frame.day.max()) & (
        (frame.day >= pd.Timestamp("2024-01-01"))
        | (frame.day + pd.Timedelta(days=30) < pd.Timestamp("2024-01-01"))
    )
    pairs = compare(
        np.asarray(pair_features),
        y,
        np.array(pair_dates),
        {
            "past_pair_frequency": [0],
            "frequency_and_skill": [0, 1],
            "frequency_skill_and_style": list(range(6)),
        },
        complete.to_numpy(),
    )
    return {
        "data_sha256": DIGESTS,
        "prediction_time": "after both rosters and champions are fixed, before play; histories from earlier UTC dates only",
        "outcome_forecast": comp,
        "partner_recurrence": pairs,
        "recurrence_definition": "Same two players appear on the same side in another recorded game within 30 days. A style is a historical performance vector. This endpoint is observed in this league archive; it does not measure personality, enjoyment, invitation acceptance, exercise or causal retention.",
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
