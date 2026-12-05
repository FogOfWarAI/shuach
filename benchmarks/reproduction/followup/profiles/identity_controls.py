"""Stress-test synthetic identity switches using disjoint players' observed chess move windows."""

import argparse
import json
from pathlib import Path

import numpy as np
from action_patterns import ARCHIVE_SHA, archive
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def windows(data, vectorizer):
    early = []
    late = []
    for _, group in data.sort_values(["day", "time", "site"]).groupby("player"):
        if len(group) < 8:
            continue
        early.append(vectorizer.transform(group.sequence.iloc[:4]).mean(axis=0).A1)
        late.append(vectorizer.transform(group.sequence.iloc[4:8]).mean(axis=0).A1)
    return np.array(early), np.array(late)


def pairs(a, b, cluster, seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(b))
    other = np.empty_like(order)
    other[order] = np.roll(order, 1)
    aa = np.vstack([a, a])
    bb = np.vstack([b, b[other]])
    design = np.abs(bb - aa)
    delta = np.linalg.norm(design, axis=1)
    cluster_change = (cluster.predict(aa) != cluster.predict(bb)).astype(float)
    return np.column_stack((design, delta, cluster_change)), np.repeat([0, 1], len(b))


def evaluate(path):
    games, _ = archive(path)
    train = games.loc[games.fold != 0]
    test = games.loc[games.fold == 0]
    vocabulary = CountVectorizer(min_df=5).fit(train.sequence)
    a, b = windows(train, vocabulary)
    c, d = windows(test, vocabulary)
    cluster = KMeans(n_clusters=5, n_init=20, random_state=13).fit(np.vstack([a, b]))
    x, y = pairs(a, b, cluster, 13)
    xx, yy = pairs(c, d, cluster, 74)
    delta = x[y == 0, -2]
    q1, q3 = np.quantile(delta, [0.25, 0.75])
    cutoff = q3 + 1.5 * (q3 - q1)
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=400)).fit(x, y)
    probability = model.predict_proba(xx)[:, 1]
    arms = {}
    for name, scores, flag in [
        ("iqr_shift", xx[:, -2], xx[:, -2] > cutoff),
        ("kmeans_and_iqr", xx[:, -2] + xx[:, -1], (xx[:, -2] > cutoff) & (xx[:, -1] == 1)),
        ("supervised_window_differences", probability, probability >= 0.5),
    ]:
        tn, fp, fn, tp = confusion_matrix(yy, flag, labels=[0, 1]).ravel()
        arms[name] = {
            "auc_for_continuous_score": float(roc_auc_score(yy, scores)),
            "switch_recall": float(tp / (tp + fn)),
            "same_player_false_alarm_fraction": float(fp / (fp + tn)),
        }
    return {
        "source": "https://database.lichess.org/",
        "archive_sha256": ARCHIVE_SHA,
        "train_source_players": len(a),
        "test_source_players": len(c),
        "test_pairs": len(xx),
        "games_per_window": 4,
        "controls": arms,
        "scope": "Each identity's first four qualifying white games are compared with its next four. Synthetic positives substitute four games from a different, deranged donor in the same split. Observed same-person windows are controls. No identities cross train/test. Detectors see only move frequency changes. The intervention is simulated and neither the labels nor the output identify actual account misuse.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.write_text(
        json.dumps(evaluate(a.archive), indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
