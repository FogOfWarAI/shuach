"""Test action-pattern skill measurement and a play-style return proxy on rated chess."""

import argparse
import hashlib
import io
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import zstandard
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ARCHIVE_SHA = "aa40b3671fa3cf1072eb182892cd90b0e1e003a4a5943492f64b77e7f3fd1635"


def action(san):
    if san.startswith("O-O"):
        return "castle"
    piece = san[0].lower() if san[0] in "KQRBN" else "p"
    return piece + ("x" if "x" in san else "q") + ("c" if "+" in san or "#" in san else "")


def archive(path):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != ARCHIVE_SHA:
            raise ValueError("Expected the January 2013 Lichess archive")
    rows, active = [], defaultdict(set)
    headers = {}
    with (
        path.open("rb") as f,
        io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(f), encoding="utf8") as stream,
    ):
        for line in stream:
            if line.startswith("["):
                key, value = line.rstrip()[1:-1].split(" ", 1)
                headers[key] = value.strip('"')
            elif line.startswith("1."):
                day = int(headers["UTCDate"].split(".")[-1])
                white, black = (headers[color].casefold() for color in ["White", "Black"])
                active[white].add(day)
                active[black].add(day)
                if headers["TimeControl"] == "180+0":
                    # Main-line SAN in this archive. Remove clock/evaluation comments before tokenizing.
                    san = [
                        t
                        for t in re.sub(r"\{[^}]*\}", " ", line).split()
                        if not t.endswith(".") and t not in {"1-0", "0-1", "1/2-1/2", "*"}
                    ]
                    if len(san) >= 29:
                        seq = " ".join(action(t) for t in san[10:29:2])
                        fold = hashlib.sha256(white.encode()).digest()[0] % 4
                        rows.append(
                            (
                                white,
                                day,
                                headers["UTCTime"],
                                headers["Site"],
                                int(headers["WhiteElo"]),
                                fold,
                                seq,
                            )
                        )
                headers = {}
    return pd.DataFrame(
        rows, columns=["player", "day", "time", "site", "elo", "fold", "sequence"]
    ), active


def metrics(y, p):
    return {"log_loss": float(log_loss(y, p)), "auc": float(roc_auc_score(y, p))}


def skill(rows):
    extremes = rows.loc[(rows.elo <= 1400) | (rows.elo >= 1800)]
    train = extremes.loc[(extremes.day <= 14) & (extremes.fold != 0)]
    test = extremes.loc[(extremes.day >= 22) & (extremes.fold == 0)]
    y_train, y_test = train.elo >= 1800, test.elo >= 1800
    result = {"training_prevalence": metrics(y_test, np.full(len(test), y_train.mean()))}
    for name, n in [("action_counts", 1), ("counts_and_patterns", 3)]:
        model = make_pipeline(
            CountVectorizer(ngram_range=(1, n), min_df=5), LogisticRegression(max_iter=400)
        )
        model.fit(train.sequence, y_train)
        result[name] = metrics(y_test, model.predict_proba(test.sequence)[:, 1])
    return {
        "train_games": len(train),
        "test_games": len(test),
        "test_white_players": int(test.player.nunique()),
        "test_high_games": int(y_test.sum()),
        "results": result,
        "scope": "White moves 6-15 classify pre-game white rating <=1400 versus >=1800. Counts and contiguous actionable motifs are trained on Jan 1-14. All test white players are disjoint and all test games are on Jan 22-31. Opponent identity and the ratings are excluded from features.",
    }


def player_windows(games, active, start):
    features, labels = [], []
    for player, block in games.sort_values(["day", "time", "site"]).groupby("player"):
        styles = block["style"].to_numpy()
        counts = np.bincount(styles, minlength=6)
        transitions = np.bincount(6 * styles[:-1] + styles[1:], minlength=36)
        features.append(
            [
                np.log1p(len(block)),
                block.day.nunique(),
                start + 6 - block.day.max(),
                *(counts / len(block)),
                *(transitions / max(len(block) - 1, 1)),
            ]
        )
        labels.append(bool(active[player].intersection(range(start + 7, start + 14))))
    return np.array(features), np.array(labels)


def engagement(rows, active):
    train = rows.loc[(rows.day <= 7) & (rows.fold != 0)].copy()
    test = rows.loc[rows.day.between(15, 21) & (rows.fold == 0)].copy()
    tokens = CountVectorizer(min_df=5)
    x = tokens.fit_transform(train.sequence).toarray()
    cluster = KMeans(n_clusters=6, n_init=20, random_state=17).fit(x)
    train["style"] = cluster.labels_
    test["style"] = cluster.predict(tokens.transform(test.sequence).toarray())
    a, y = player_windows(train, active, 1)
    b, z = player_windows(test, active, 15)
    result = {}
    for name, width in [
        ("activity_and_recency", 3),
        ("plus_style_mix", 9),
        ("plus_style_transitions", 45),
    ]:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=300))
        model.fit(a[:, :width], y)
        result[name] = metrics(z, model.predict_proba(b[:, :width])[:, 1])
    return {
        "train_players": len(a),
        "test_players": len(b),
        "test_returns": int(z.sum()),
        "results": result,
        "scope": "A six-cluster game-style model uses only training-window move counts. The outcome is any recorded rated standard game of either color in the next seven days. Cohorts use 3+0 white games lasting at least 29 plies and disjoint white identities. This is a transfer of pattern aggregation and engagement prediction. Psychological style and original Rummy engagement classes are unobserved.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rows, active = archive(args.archive)
    report = {
        "archive": "https://database.lichess.org/standard/lichess_db_standard_rated_2013-01.pgn.zst",
        "sha256": ARCHIVE_SHA,
        "eligible_games": len(rows),
        "rating_band": skill(rows),
        "return_proxy": engagement(rows, active),
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
