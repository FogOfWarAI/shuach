"""Test whether macro-economy and interaction measurements transfer to known RTS leagues."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, log_loss, mean_absolute_error
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits


def evaluate(path):
    with zipfile.ZipFile(path) as z:
        with z.open("SkillCraft1_Dataset.csv") as f:
            df = pd.read_csv(f, na_values="?")
    if not df.GameID.is_unique:
        raise ValueError("repeated replay IDs")
    y = df.LeagueIndex.to_numpy()
    control = ["APM"]
    inputs = [
        "SelectByHotkeys",
        "AssignToHotkeys",
        "UniqueHotkeys",
        "NumberOfPACs",
        "GapBetweenPACs",
        "ActionLatency",
        "ActionsInPAC",
    ]
    macro = [
        "WorkersMade",
        "UniqueUnitsMade",
        "ComplexUnitsMade",
        "ComplexAbilitiesUsed",
        "TotalMapExplored",
    ]
    split = StratifiedKFold(5, shuffle=True, random_state=181)
    output = {}
    for name, columns in (
        ("training_league_frequency", []),
        ("apm", control),
        ("apm_and_inputs", control + inputs),
        ("apm_and_macro", control + macro),
        ("inputs_and_macro", control + inputs + macro),
    ):
        folds = []
        for train, test in split.split(df, y):
            classes = np.unique(y[train])
            if columns:
                fit = HistGradientBoostingClassifier(
                    max_iter=75, max_leaf_nodes=9, l2_regularization=1, random_state=181
                ).fit(df.iloc[train][columns], y[train])
                prob = fit.predict_proba(df.iloc[test][columns])
            else:
                prob = np.tile([(y[train] == k).mean() for k in classes], (len(test), 1))
            pred = classes[np.argmax(prob, axis=1)]
            median = classes[np.argmax(np.cumsum(prob, axis=1) >= 0.5, axis=1)]
            folds.append(
                {
                    "test": len(test),
                    "log_loss": log_loss(y[test], prob, labels=classes),
                    "balanced_accuracy": balanced_accuracy_score(y[test], pred),
                    "median_absolute_class_error_mean": mean_absolute_error(y[test], median),
                }
            )
        output[name] = {
            "features": columns,
            "folds": folds,
            "pooled_log_loss": sum(v["test"] * v["log_loss"] for v in folds) / len(y),
        }
    return {
        "source": "https://archive.ics.uci.edu/dataset/272/skillcraft1+master+table+dataset",
        "archive_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "games": len(df),
        "seed": 181,
        "class_counts": {str(k): int((y == k).sum()) for k in np.unique(y)},
        "models": output,
        "protocol": "Same stratified five-fold splits. All features are post-replay control or economy summaries. GameID and the demographic/play-time answers are excluded. Player IDs and time stamps for account-disjoint or prospective evaluation are unavailable.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    with threadpool_limits(1):
        result = evaluate(a.archive)
    a.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n"
    )
