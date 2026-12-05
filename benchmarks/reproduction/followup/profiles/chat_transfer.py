"""Measure early all-chat signals on public Dota matches without publishing messages."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def evaluate(root):
    files = {k: root / f"dota-{k}.zip" for k in ("chat", "match")}
    hashes = {k: hashlib.sha256(f.read_bytes()).hexdigest() for k, f in files.items()}
    chat = pd.read_csv(files["chat"], usecols=["match_id", "key", "time", "slot"]).dropna()
    chat = chat[chat.slot.between(0, 9)].sort_values(["match_id", "time"])
    chat["team"] = (chat.slot >= 5).astype(int)
    games = pd.read_csv(files["match"]).sort_values(["start_time", "match_id"])
    cutoff = int(games.start_time.quantile(0.8))
    reports = {}
    for seconds in (300, 600):
        sample = games[games.duration > seconds].copy()
        train = (sample.start_time + sample.duration < cutoff).to_numpy()
        test = (sample.start_time >= cutoff).to_numpy()
        y = sample.radiant_win.astype(int).to_numpy()
        filtered = chat[chat.time.between(0, seconds)]
        z = filtered.groupby(["match_id", "team"]).agg(
            words=("key", lambda xs: " ".join(xs.astype(str))),
            messages=("key", "size"),
            speakers=("slot", "nunique"),
            length=("key", lambda xs: xs.str.len().sum()),
        )
        sides = [z.xs(i, level="team").reindex(sample.match_id) for i in (0, 1)]
        counts = (
            sides[0][["messages", "speakers", "length"]].fillna(0).to_numpy()
            - sides[1][["messages", "speakers", "length"]].fillna(0).to_numpy()
        )
        docs = [s.words.fillna("").to_numpy() for s in sides]
        vec = TfidfVectorizer(min_df=5, max_features=5000, sublinear_tf=True)
        vec.fit(np.concatenate([a[train] for a in docs]))
        bow = vec.transform(docs[0]) - vec.transform(docs[1])
        summary = csr_matrix(StandardScaler().fit(counts[train]).transform(counts))
        pred = {"training_side_rate": np.repeat(y[train].mean(), test.sum())}
        for name, x in (
            ("activity_counts", summary),
            ("activity_and_words", hstack([summary, bow]).tocsr()),
        ):
            pred[name] = (
                LogisticRegression(C=0.5, max_iter=500)
                .fit(x[train], y[train])
                .predict_proba(x[test])[:, 1]
            )
        reports[seconds] = {
            "train": int(train.sum()),
            "test": int(test.sum()),
            "training_terms": len(vec.vocabulary_),
            "test_games_with_chat": int(sample.loc[test, "match_id"].isin(filtered.match_id).sum()),
            "metrics": {
                k: {"log_loss": log_loss(y[test], v), "auc": roc_auc_score(y[test], v)}
                for k, v in pred.items()
            },
        }
    return {
        "source": "https://www.kaggle.com/datasets/devinanzelmo/dota-2-matches",
        "archives_sha256": hashes,
        "start_time_cutoff": cutoff,
        "results": reports,
        "limits": "Public all-chat, with timestamps and roster slots. No private team channel or team-skill label. The endpoint is observed match outcome after the first 5 or 10 minutes. Empty chats remain in both arms.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    with threadpool_limits(1):
        result = evaluate(a.data)
    a.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n"
    )
