"""Transfer the disclosed predict-then-optimize idea to observed Lichess starts."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gamematch.matching.pool_models import MonotoneWaitPredictor
from gamematch.matching.wait_budget import plan_waits


def run(path):
    with gzip.open(path, "rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    if sha != "f2fe8d01093dfe5e719f49ad6f966ae6453818cfe856fcb79027897033c6b19e":
        raise ValueError("input differs from the three-day Lichess reconstruction")
    data = []
    for chunk in pd.read_csv(path, chunksize=200000):
        sample = chunk.query(
            "speed=='blitz' and base_s==180 and inc_s==0 and white_elo>=2200 and white_elo<3000"
        )
        data.append(sample[["ts_unix", "white_elo"]])
    starts = pd.concat(data)
    day0 = 1788220800
    waits = np.array([1, 2, 4, 8])
    features, labels, times = [], [], []
    for band, pool in starts.groupby(starts.white_elo // 50):
        t = np.sort(pool.ts_unix.to_numpy())
        for day in range(3):
            s = t[(t >= day0 + 86400 * day) & (t < day0 + 86400 * (day + 1))]
            if len(s) < 6:
                continue
            gaps = np.diff(s)
            windows = np.lib.stride_tricks.sliding_window_view(np.log1p(gaps), 4)[:-1]
            when = s[4:-1]
            hour = (when % 86400) / 86400 * 2 * np.pi
            context = np.column_stack(
                [np.full(len(when), (band - 44) / 16), np.sin(hour), np.cos(hour)]
            )
            features.append(
                np.concatenate(
                    [windows[:, :, None] / 4, np.repeat(context[:, None, :], 4, axis=1)], axis=2
                )
            )
            labels.append(gaps[4:, None] <= waits)
            times.extend(when)
    contexts = np.concatenate(features)
    targets = np.concatenate(labels)
    times = np.asarray(times)
    rng = np.random.default_rng(9)
    train = np.flatnonzero(times < day0 + 2 * 86400)
    test = np.flatnonzero(times >= day0 + 2 * 86400)
    test = test[np.argsort(times[test], kind="stable")]
    rng.shuffle(train)
    train = train[:16384]
    # Use the first 4096 complete test arrivals to keep exact DP inexpensive.
    test = test[: 4096 // 16 * 16]
    assert len(test) == 4096 and len(train) == 16384
    torch.set_num_threads(2)
    torch.manual_seed(9)
    model = MonotoneWaitPredictor(4, 4, 4, width=8)
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    x = torch.tensor(contexts, dtype=torch.float32)
    y = torch.tensor(targets, dtype=torch.float32)
    for _ in range(8):
        rng.shuffle(train)
        for batch in np.array_split(train, len(train) // 256):
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x[batch]), y[batch])
            loss.backward()
            opt.step()
    with torch.no_grad():
        prediction = model(x[test]).sigmoid().numpy()
    assert (np.diff(prediction, axis=1) >= 0).all()
    stats = {}

    def score(name, chosen):
        ok = targets[test][np.arange(len(test)), chosen]
        stats[name] = dict(
            proxy_success_rate=float(ok.mean()), mean_budget_seconds=float(waits[chosen].mean())
        )

    score("uniform_four_seconds", np.full(len(test), 2))
    for name, prob in (
        ("training_prevalence", np.broadcast_to(targets[train].mean(0), prediction.shape)),
        ("trained_transformer", prediction),
    ):
        ids = []
        for p in prob.reshape(-1, 16, 4):
            plan = plan_waits(p, waits, 64, dual_iterations=12)
            assert plan["total_wait"] <= 64
            ids.extend(plan["choice"])
        score(name, ids)
    return dict(
        uncompressed_sha256=sha,
        seed=9,
        eligible_chess_game_starts=len(starts),
        train=len(train),
        test=len(test),
        windows="train Sep 1-2, test first 4096 eligible starts Sep 3 UTC",
        target="next distinct game in the same rating band starts within timeout; rating of White only",
        proxy_brier_score=float(np.square(prediction - targets[test]).mean()),
        policies=stats,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("starts", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(run(a.starts), indent=2) + "\n", encoding="utf8")
