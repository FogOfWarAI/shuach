"""FDG 2021, Table 1 on a public independent NA solo-ranked mastery cohort."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import nn

SHA = "842c4067f2852b53e0c6f5a1be9ac842f8effe9f01834c8c228fef4af73b9e0c"


def dnn(x, y, ix, test, seed):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    blocks = []
    width = x.shape[1]
    for n in (160, 128, 64, 32, 16):
        layer = nn.Linear(width, n)
        nn.init.kaiming_normal_(layer.weight)
        blocks.extend([layer, nn.ELU(), nn.Dropout(0.0069), nn.BatchNorm1d(n)])
        width = n
    net = nn.Sequential(*blocks, nn.Linear(width, 1))
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    X, Y = torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    for _ in range(20):
        net.train()
        for batch in torch.as_tensor(ix)[torch.randperm(len(ix))].split(64):
            if len(batch) < 2:
                continue
            opt.zero_grad()
            nn.functional.binary_cross_entropy_with_logits(
                net(X[batch]).ravel(), Y[batch]
            ).backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        return net(X[test]).ravel().sigmoid().numpy()


def evaluate(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected mastery cohort")
    df = pd.read_csv(path)
    if df.duplicated().any() or len(df.columns) != 45 or df.isna().any().any():
        raise ValueError("Malformed 44-feature ranked release")
    y = df.pop("Blue Won").to_numpy()
    X = df.to_numpy()
    train, test = train_test_split(np.arange(len(y)), test_size=0.2, random_state=140, stratify=y)
    folds = [
        (train[a], train[b])
        for a, b in StratifiedKFold(n_splits=10, shuffle=True, random_state=140).split(
            train, y[train]
        )
    ]

    def fit_score(tr, va):
        z = StandardScaler().fit(X[tr]).transform(X)
        columns = df.columns.get_indexer(["Blue Winrates Avg", "Red Winrates Avg"])
        models = {
            "SVC": (SVC(kernel="poly", C=8, coef0=1, tol=0.01), z),
            "KNN": (
                KNeighborsClassifier(leaf_size=5, n_neighbors=600, p=1, weights="distance"),
                z[:, columns],
            ),
            "RF": (
                RandomForestClassifier(
                    n_estimators=350,
                    min_samples_leaf=3,
                    min_samples_split=10,
                    max_features=7,
                    n_jobs=2,
                    random_state=140,
                ),
                z,
            ),
            "GBOOST": (
                GradientBoostingClassifier(learning_rate=0.14, n_estimators=55, random_state=140),
                z,
            ),
        }
        scores = {}
        for name, (model, data) in models.items():
            model.fit(data[tr], y[tr])
            p = (
                model.predict_proba(data[va])[:, 1]
                if hasattr(model, "predict_proba")
                else model.decision_function(data[va])
            )
            scores[name] = {
                "accuracy": accuracy_score(y[va], model.predict(data[va])),
                "auc": roc_auc_score(y[va], p),
            }
        p = dnn(z, y, tr, va, 140)
        scores["DNN"] = {
            "accuracy": accuracy_score(y[va], p >= 0.5),
            "auc": roc_auc_score(y[va], p),
        }
        return scores

    return {
        "record": 140,
        "source": "https://github.com/reneleogp/ML-Prediction-LoL/tree/13f7dbe0da8569f9947c722a1082600c2aa7a6a6",
        "sha256": SHA,
        "rows": len(X),
        "training": len(train),
        "heldout": len(test),
        "features": len(df.columns),
        "cv": [fit_score(a, b) for a, b in folds],
        "holdout": fit_score(train, test),
        "published_accuracy": {
            "SVC": 0.743,
            "KNN": 0.727,
            "RF": 0.747,
            "GBOOST": 0.754,
            "DNN": 0.751,
        },
        "scope": "Independent NA season 11/12 third-party aggregates; season-wide win rates may include target and future matches. This measures retrospective classification, not verified pregame prediction. Original 2020 cohort/weights/split unavailable. DNN uses local Adam lr .001, 20 epochs and batch 64.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(evaluate(a.data), indent=2) + "\n", encoding="utf8")
