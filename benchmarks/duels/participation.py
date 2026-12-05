"""Predict next-day reappearance of active accounts in one Lichess archive."""

import argparse
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
import zstandard
from lichess import ARCHIVE, SHA256, day_interval, headers
from sklearn.metrics import log_loss, roc_auc_score

from gamematch.models.participation import (
    FEATURE_NAMES,
    NextDayParticipation,
    participation_features,
)


def load_activity(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Expected the pinned Lichess January 2013 standard-rated archive")
    activity = [Counter() for _ in range(32)]
    excluded_ids = {"", "?", "-", "anonymous"}
    counts = Counter()
    sites = set()
    with (
        path.open("rb") as compressed,
        io.TextIOWrapper(
            zstandard.ZstdDecompressor().stream_reader(compressed), encoding="utf-8"
        ) as pgn,
    ):
        for game in headers(pgn):
            counts["archive_games"] += 1
            if not game["UTCDate"].startswith("2013.01."):
                counts["game_date_outside_january"] += 1
                continue
            site = game["Site"]
            if site in sites:
                raise ValueError(f"Repeated game in the archive: {site}")
            sites.add(site)
            counts["january_games"] += 1
            day = int(game["UTCDate"][-2:])
            names = [game[k].strip().casefold() for k in ("White", "Black")]
            counts["unknown_player_slots"] += sum(name in excluded_ids for name in names)
            activity[day].update(name for name in dict.fromkeys(names) if name not in excluded_ids)
    counts["known_accounts_in_january"] = len(set().union(*activity))
    return activity, counts


def account_days(activity, anchor_days):
    features, labels, accounts, dates = [], [], [], []
    for day in anchor_days:
        for account, games_today in sorted(activity[day].items()):
            history = [activity[d][account] if d >= 1 else 0 for d in range(day - 6, day)]
            features.append(participation_features(games_today, history))
            labels.append(int(account in activity[day + 1]))
            accounts.append(account)
            dates.append(day)
    return np.asarray(features), np.asarray(labels), np.asarray(accounts), np.asarray(dates)


def risk_set(labels, accounts):
    return {
        "account_days": len(labels),
        "unique_accounts": len(np.unique(accounts)),
        "next_day_positive_rows": int(labels.sum()),
        "next_day_positive_fraction": float(labels.mean()),
    }


def scores(labels, predictions):
    return {
        "brier": float(np.mean((predictions - labels) ** 2)),
        "log_loss_nats": float(log_loss(labels, predictions, labels=[0, 1])),
        "roc_auc": float(roc_auc_score(labels, predictions)),
    }


def evaluate(path):
    activity, counts = load_activity(path)
    x_full, y_full, full_accounts, full_days = account_days(activity, range(1, 20))
    # January 7 is the first anchor with all six preceding days inside the archive.
    complete = full_days >= 7
    x_train, y_train, train_accounts = x_full[complete], y_full[complete], full_accounts[complete]
    x_test, y_test, test_accounts, test_days = account_days(activity, range(22, 31))
    prior = np.full(len(y_test), y_train.mean())
    model = NextDayParticipation().fit(x_train, y_train)
    p = model.predict_proba(x_test)[:, 1]
    partial_window_model = NextDayParticipation().fit(x_full, y_full)
    per_day = []
    for day in np.unique(test_days):
        subset = test_days == day
        per_day.append(
            {
                "anchor_day": int(day),
                **risk_set(y_test[subset], test_accounts[subset]),
                "constant_brier": float(np.mean((y_test[subset] - prior[subset]) ** 2)),
                "logistic_brier": float(np.mean((y_test[subset] - p[subset]) ** 2)),
            }
        )
    known_train = np.isin(test_accounts, np.unique(train_accounts))
    losses = (p - y_test) ** 2 - (prior - y_test) ** 2
    return {
        "source": f"https://database.lichess.org/standard/{ARCHIVE}",
        "sha256": SHA256,
        "endpoint": "At least one recorded standard-rated game start by the same account on the next UTC date in this archive",
        "features": list(FEATURE_NAMES),
        "standardized_logistic_coefficients": dict(zip(FEATURE_NAMES, model.coef_[0].tolist())),
        "logistic_intercept": float(model.intercept_[0]),
        "split_utc_2013_01": {
            "training_anchors": [7, 19],
            "latest_training_outcome_day": 20,
            "embargo_day": 21,
            "test_anchors": [22, 30],
            "latest_test_outcome_day": 31,
        },
        "archive_counts": dict(counts),
        "train": risk_set(y_train, train_accounts),
        "test": {
            **risk_set(y_test, test_accounts),
            "unique_accounts_seen_as_training_anchors": len(np.unique(test_accounts[known_train])),
            "account_days_seen_as_training_accounts": int(known_train.sum()),
        },
        "scores": {
            "training_prevalence": scores(y_test, prior),
            "activity_logistic": scores(y_test, p),
        },
        "paired_brier_logistic_minus_constant": day_interval(test_days, losses),
        "sensitivity_training_anchors_01_to_19_left_truncated": {
            "train": risk_set(y_full, full_accounts),
            "training_prevalence": scores(y_test, np.full(len(y_test), y_full.mean())),
            "activity_logistic": scores(y_test, partial_window_model.predict_proba(x_test)[:, 1]),
        },
        "daily_test": per_day,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(evaluate(args.archive), indent=2) + "\n", encoding="utf-8", newline="\n"
    )
