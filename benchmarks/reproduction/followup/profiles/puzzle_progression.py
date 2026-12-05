"""Compare published puzzle-game telemetry under three explicitly transferred tasks."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression

DATA = {
    "candy": (
        "https://raw.githubusercontent.com/ryanschaub/Level-Difficulty-in-Candy-Crush-Saga/master/candy_crush.csv",
        "3ab0b9126993b8b7b9a900a7257e7684f8202e85655dd3cd49b69a8e7682a5dc",
    ),
    "cookie": (
        "https://raw.githubusercontent.com/ryanschaub/Mobile-Games-A-B-Testing-with-Cookie-Cats/master/cookie_cats_original_order.csv",
        "cad09a77a38885694960f051c78ce5b941a6951b21be583e62943b1d519682ea",
    ),
}


def read(path, key):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DATA[key][1]:
        raise ValueError(f"Unexpected {key} archive")
    return pd.read_csv(path)


def level_features(frame):
    # A day's play has unknown within-day ordering. Score all rows before updating.
    wins, attempts = Counter(), Counter()
    days = []
    for date, day in frame.groupby("dt", sort=True):
        enriched = []
        for r in day.itertuples():
            population = (wins["all"] + 1) / (attempts["all"] + 2)
            keys = [("level", r.level), ("player", r.player_id), (r.player_id, r.level - 1)]
            rates = [(wins[k] + 8 * population) / (attempts[k] + 8) for k in keys]
            enriched.append([logit(p) for p in rates] + [int(attempts[keys[2]] > 0)])
        day = day.copy()
        day[["level_rate", "player_rate", "prior_level_rate", "prior_level_seen"]] = enriched
        days.append(day)
        for r in day.itertuples():
            for k in ["all", ("level", r.level), ("player", r.player_id), (r.player_id, r.level)]:
                wins[k] += r.num_success
                attempts[k] += r.num_attempts
    return pd.concat(days, ignore_index=True)


def progression(raw):
    valid = (raw.num_attempts > 0) & raw.num_success.between(0, raw.num_attempts)
    data = level_features(raw.loc[valid])
    train = data.loc[data.dt.between("2014-01-02", "2014-01-05")]
    test = data.loc[data.dt >= "2014-01-06"].copy()
    models = {}
    for name, features in {
        "level": ["level_rate"],
        "level_and_player": ["level_rate", "player_rate"],
        "with_previous_level": [
            "level_rate",
            "player_rate",
            "prior_level_rate",
            "prior_level_seen",
        ],
    }.items():
        x = train[features].to_numpy()
        weights = np.r_[train.num_success, train.num_attempts - train.num_success]
        model = LogisticRegression(C=1, max_iter=200).fit(
            np.vstack([x, x]), np.repeat([1, 0], len(x)), sample_weight=weights
        )
        p = model.predict_proba(test[features].to_numpy())[:, 1]
        wins = test.num_success
        losses = test.num_attempts - wins
        test[name] = p
        models[name] = {
            "attempt_log_loss": float(
                -(wins * np.log(p) + losses * np.log1p(-p)).sum() / test.num_attempts.sum()
            ),
            "attempt_brier": float(
                (wins * (1 - p) ** 2 + losses * p**2).sum() / test.num_attempts.sum()
            ),
        }
    # Retrospective choices among levels actually played on a day. All candidates have outcomes.
    groups = [g for _, g in test.groupby(["player_id", "dt"]) if len(g) >= 2]
    rerank = {}
    for name in models:
        chosen = pd.DataFrame(
            [g.sort_values("level").loc[lambda s: (s[name] - 0.5).abs().idxmin()] for g in groups]
        )
        rerank[name] = {
            "groups": len(chosen),
            "mean_observed_success_fraction": float(
                (chosen.num_success / chosen.num_attempts).mean()
            ),
            "mean_abs_observed_distance_to_half": float(
                (chosen.num_success / chosen.num_attempts - 0.5).abs().mean()
            ),
        }
    return {
        "rows_raw": len(raw),
        "zero_attempt_rows": int((raw.num_attempts == 0).sum()),
        "success_exceeds_attempt_rows": int((raw.num_success > raw.num_attempts).sum()),
        "invalid_rows_excluded_union": int((~valid).sum()),
        "test_rows": len(test),
        "test_attempts": int(test.num_attempts.sum()),
        "test_players": int(test.player_id.nunique()),
        "levels": int(data.level.nunique()),
        "test_rows_with_prior_day_previous_level": int(test.prior_level_seen.sum()),
        "test_dates": sorted(test.dt.unique().tolist()),
        "prediction": models,
        "observed_level_reranking": rerank,
        "scope": "Daily binomial counts. Jan 1 initializes histories, Jan 2-5 fit coefficients, Jan 6-7 score using preceding days only. The preceding numbered level proxies prerequisite exposure. The recommendation target is 50% attempt success and ties use lower level. Candidate sets are retrospectively restricted to levels actually played. This cannot estimate free-choice policy value or identify mechanism-specific skill prerequisites.",
    }


def gates(frame):
    assert frame.userid.is_unique and not frame.isna().any().any()
    assert set(frame.version.unique()) == {"Gate at lvl 30", "Gate at lvl 40"}
    arm = {str(k): frame.loc[frame.version == f"Gate at lvl {k}"] for k in [30, 40]}
    result = {}
    for col in ["retention_7", "retention_1"]:
        assert frame[col].dtype == bool
        means = {k: float(v[col].mean()) for k, v in arm.items()}
        diff = means["40"] - means["30"]
        se = np.sqrt(sum(p * (1 - p) / len(arm[k]) for k, p in means.items()))
        result[col] = {
            "rate": means,
            "risk_difference_40_minus_30": diff,
            "wald_95_interval": [diff - norm.ppf(0.975) * se, diff + norm.ppf(0.975) * se],
        }
    return {
        "randomized_players": len(frame),
        "group_sizes": {k: len(v) for k, v in arm.items()},
        "intention_to_treat": result,
        "primary_endpoint": "retention_7",
        "scope": "Fixed progression-gate placement at level 30 or 40 as assigned at installation. Includes all assigned players regardless of reaching either gate. The proxy measures returns on days 1 and 7. Per-player adaptive difficulty, session duration and the original progression graph are unavailable.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candy", type=Path)
    p.add_argument("cookie", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    report = {
        "sources_and_sha256": DATA,
        "candy_crush": progression(read(a.candy, "candy")),
        "cookie_cats": gates(read(a.cookie, "cookie")),
    }
    a.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
