"""Transfer learning-curve and churn-prediction components to observable player histories."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss, mean_absolute_error, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "pandaskill"))
from replay import DIGESTS, read


def evaluate(path):
    df = read(path)
    df["day"] = pd.to_datetime(df.date.str[:10])
    fields = ["win", "kda", "gold_per_minute"]
    df["kda"] = df.kda.clip(upper=20)
    # Normalize in-game performance by role using only an early reference period.
    early = df[df.day < "2022-01-01"]
    summary = early.groupby("role")[fields].agg(["mean", "std"])
    for f in fields:
        df[f] = (df[f] - df.role.map(summary[(f, "mean")])) / df.role.map(summary[(f, "std")])
    scale = df.groupby(["player_id", "day"])[fields].mean()
    rows = []
    last = df.day.max()
    for _, group in scale.groupby(level=0):
        values = group.to_numpy()
        dates = group.index.get_level_values("day")
        # Ten-day blocks avoid repeatedly scoring overlapping forecast windows.
        for end in range(10, len(group) + 1, 10):
            block = values[end - 10 : end]
            day = dates[end - 1]
            if day < pd.Timestamp("2022-01-01"):
                continue
            following = len(group) >= end + 10
            future = values[end : end + 10].mean(0) if following else np.full(3, np.nan)
            rows.append(
                (
                    day,
                    dates[end + 9] if following else pd.NaT,
                    np.r_[
                        block.mean(0),
                        block[-5:].mean(0) - block[:5].mean(0),
                        (dates[end - 1] - dates[end - 10]).days,
                        np.log1p(end),
                    ],
                    future,
                    int(len(dates) > end and (dates[end] - day).days <= 30),
                )
            )
    day, finish, x, future, again = zip(*rows)
    day = pd.DatetimeIndex(day)
    finish = pd.DatetimeIndex(finish)
    x = np.asarray(x)
    future = np.asarray(future)
    again = np.asarray(again)
    split = pd.Timestamp("2024-01-01")
    train = finish < split
    test = (day >= split) & finish.notna()
    report = {}
    for name, cols in (("past_level", slice(0, 3)), ("level_trend_and_exposure", slice(None))):
        fit = make_pipeline(StandardScaler(), Ridge(alpha=5)).fit(x[train, cols], future[train])
        pred = fit.predict(x[test, cols])
        report[name] = dict(
            zip(fields, mean_absolute_error(future[test], pred, multioutput="raw_values"))
        )
    report["repeat_last_level"] = dict(
        zip(fields, mean_absolute_error(future[test], x[test, :3], multioutput="raw_values"))
    )
    train_r = day + pd.Timedelta(30, "d") < split
    test_r = (day >= split) & (day + pd.Timedelta(30, "d") <= last)
    predictors = {"training_rate": np.full(test_r.sum(), again[train_r].mean())}
    for name, cols in (("exposure_and_spacing", [6, 7]), ("exposure_and_performance", range(8))):
        model = make_pipeline(StandardScaler(), LogisticRegression()).fit(
            x[train_r][:, cols], again[train_r]
        )
        predictors[name] = model.predict_proba(x[test_r][:, cols])[:, 1]
    return {
        "source_sha256": DIGESTS,
        "reference_ends": "2022-01-01",
        "frozen_test_starts": "2024-01-01",
        "next_ten_match_days": {
            "train": int(train.sum()),
            "test": int(test.sum()),
            "mae_in_role_reference_sd": report,
        },
        "reappearance_in_30_days": {
            "train": int(train_r.sum()),
            "test": int(test_r.sum()),
            "metrics": {
                name: {
                    "log_loss": log_loss(again[test_r], p),
                    "auc": roc_auc_score(again[test_r], p),
                }
                for name, p in predictors.items()
            },
        },
        "scope": "Complete professional match-day histories for future performance; reappearance includes those without a later game and censors the final 30 days. League participation and change in observed performance do not identify player churn, learning causality or an intervention effect.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    a.output.write_text(
        json.dumps(evaluate(a.data), indent=2, allow_nan=False) + "\n",
        encoding="utf8",
        newline="\n",
    )
