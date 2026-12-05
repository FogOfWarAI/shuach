"""Evaluate six DeepSkill evidence model families on its cited PUBG corpus."""

import argparse
import hashlib
import io
import json
import struct
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error
from threadpoolctl import threadpool_limits

from gamematch.models.telemetry_evidence import team_evidence_models

SOURCE = "https://api.kaggle.com/v1/datasets/download/skihikingkevin/pubg-match-deaths/aggregate%2Fagg_match_stats_0.csv"
SHA = "d84a9ffd3a320e85dfa546d2a2e95a0a80b9aab2e06ef8b880f8f26906159a5b"


def evaluate(path):
    raw = path.read_bytes()
    if len(raw) != 4194304 or hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("expected first four MiB of the public compressed aggregate shard zero")
    name_len, extra_len = struct.unpack_from("<HH", raw, 26)
    csv = zlib.decompressobj(-15).decompress(raw[30 + name_len + extra_len :])
    frame = pd.read_csv(io.BytesIO(csv[: csv.rfind(b"\n") + 1]))
    # The final match crosses the byte-range boundary.
    frame = frame[(frame.match_id != frame.match_id.iloc[-1]) & (frame.party_size > 1)].dropna()
    columns = [
        "player_assists",
        "player_dbno",
        "player_dist_ride",
        "player_dist_walk",
        "player_dmg",
        "player_kills",
    ]
    grouped = frame.groupby(["date", "match_id", "team_id"])
    teams = grouped[columns].mean()
    meta = grouped.agg(
        party=("party_size", "first"),
        n=("player_name", "nunique"),
        size=("game_size", "first"),
        place=("team_placement", "first"),
        distinct_place=("team_placement", "nunique"),
    ).reset_index()
    meta = meta[
        (meta.distinct_place == 1) & (meta.n == meta.party) & meta.place.between(1, meta["size"])
    ].copy()
    meta = meta.merge(teams.reset_index(), validate="one_to_one").sort_values(
        ["date", "match_id", "team_id"]
    )
    x = meta[columns].to_numpy()
    y = (1 - (meta.place - 1) / (meta["size"] - 1)).to_numpy()
    dates = sorted(meta.date.unique())
    cutoff = dates[int(0.8 * len(dates))]
    train = (meta.date < cutoff).to_numpy()
    metrics = {}
    with threadpool_limits(limits=2):
        for key, model in {"training_median": None, **team_evidence_models(42)}.items():
            p = (
                np.repeat(np.median(y[train]), (~train).sum())
                if model is None
                else model.fit(x[train], y[train]).predict(x[~train])
            )
            metrics[key] = {
                "mae": float(mean_absolute_error(y[~train], p)),
                "median_split_balanced_accuracy": float(
                    balanced_accuracy_score(y[~train] >= 0.5, p >= 0.5)
                ),
            }
    return {
        "record": 83,
        "source": SOURCE,
        "sha256_first_four_mib": SHA,
        "source_rows": len(frame),
        "cutoff": str(cutoff),
        "train_team_matches": int(train.sum()),
        "test_team_matches": int((~train).sum()),
        "train_games": int(meta.loc[train, "match_id"].nunique()),
        "test_games": int(meta.loc[~train, "match_id"].nunique()),
        "endpoint": "single-game finishing percentile, using completed squad mean combat and movement. This is not a validated latent-skill or expertise label.",
        "features": columns,
        "metrics": metrics,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prefix", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.write_text(json.dumps(evaluate(a.prefix), indent=2) + "\n", encoding="utf-8")
