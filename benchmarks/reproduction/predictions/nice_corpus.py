"""NICE on a seeded player cohort from its cited LoL corpus, with external patch dates."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

from gamematch.models.nice import choice_factors


def read(data, champions, seed):
    # The released original CSV has no header; the Dataverse DDI treats the first
    # observation as variable names. Check membership/side structure before use.
    if (
        hashlib.sha256(champions.read_bytes()).hexdigest()
        != "aa86293ed7f8460e1ebc2eb2191b62692f41f9c5aaac106a2c56efcc3992a1fd"
    ):
        raise ValueError("unexpected Riot 6.22.1 dictionary")
    columns = [0, 1, 2, 4, 6, 7, 8, 9, 10, 11, 14, 15]
    if data.is_dir():
        import io

        manifest = json.loads(
            Path(__file__).with_name("nice-ranges.json").read_text(encoding="utf-8")
        )
        frames = []
        for item in manifest:
            raw = (data / item["file"]).read_bytes()
            if hashlib.sha256(raw).hexdigest() != item["sha256"]:
                raise ValueError("Dataverse slice checksum mismatch")
            frames.append(
                pd.read_csv(
                    io.BytesIO(b"\n".join(raw.splitlines()[1:-1])), header=None, usecols=columns
                )
            )
        sample = pd.concat(frames, ignore_index=True)
        counts = sample[0].value_counts().to_dict()
        digest = None
    else:
        if data.stat().st_size != 1337198645:
            raise ValueError("expected complete original Dataverse 3036290 CSV")
        hasher = hashlib.sha256()
        with data.open("rb") as handle:
            for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
                hasher.update(chunk)
        digest = hasher.hexdigest()
        if digest != "991bb626c4fa584f291715755991fdc3f717b1f2de6ccab5a1aaa7cfec310eca":
            raise ValueError("unexpected full Dataverse source digest")
        counts = Counter()
        for block in pd.read_csv(data, header=None, usecols=[0], chunksize=250000):
            counts.update(block[0].dropna().astype(int).value_counts().to_dict())
    rng = np.random.default_rng(seed)
    eligible = sorted(k for k, v in counts.items() if v >= 15)
    chosen = set(rng.choice(eligible, size=min(len(eligible), 512), replace=False))
    blocks = (
        [sample]
        if data.is_dir()
        else pd.read_csv(data, header=None, usecols=columns, chunksize=250000)
    )
    frame = (
        pd.concat(block[block[0].isin(chosen)] for block in blocks).dropna().reset_index(drop=True)
    )
    roster = json.loads(champions.read_text(encoding="utf-8"))["data"]
    types = {int(c["key"]): c["tags"][0] for c in roster.values()}
    if (
        not set(frame[6]).issubset(types)
        or not set(frame[11]).issubset({0, 1})
        or not set(frame[7]).issubset({100, 200})
    ):
        raise ValueError("champion, outcome or side field fails schema checks")
    if (frame.groupby([1, 7])[11].nunique() > 1).any():
        raise ValueError("outcome varies within a match-side")
    frame["champion_type"] = frame[6].map(types)
    calendar = pd.read_csv(Path(__file__).with_name("patch-dates.csv"), dtype=str)
    day = frame[2].str[:10].to_numpy()
    idx = np.searchsorted(calendar.date.to_numpy(), day, side="right") - 1
    if np.any(idx < 0):
        raise ValueError("game predates calendar")
    frame["patch"] = calendar.patch.to_numpy()[idx]
    frame["test"] = False
    for _, group in frame.groupby(0):
        frame.loc[
            rng.choice(group.index, size=max(1, round(0.2 * len(group))), replace=False), "test"
        ] = True
    return frame, len(counts), len(eligible), digest


def fit_score(x, y, test, seed):
    idx = np.flatnonzero(~test)
    rng = np.random.default_rng(seed)
    order = rng.permutation(idx)
    valid, train = np.split(order, [max(1, len(order) // 10)])
    scaler = StandardScaler().fit(x[train])
    x = torch.tensor(scaler.transform(x), dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.float32)
    torch.manual_seed(seed)
    layers = []
    size = x.shape[1]
    for width in (256, 128, 64, 32, 16, 8, 4, 2):
        layers.extend([nn.Linear(size, width), nn.LeakyReLU()])
        size = width
    model = nn.Sequential(*layers, nn.Linear(size, 1))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-7)
    best = np.inf
    for epoch in range(1, 201):
        model.train()
        for batch in np.array_split(rng.permutation(train), int(np.ceil(len(train) / 2048))):
            optimizer.zero_grad()
            F.binary_cross_entropy_with_logits(model(x[batch]).ravel(), y[batch]).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            cost = F.binary_cross_entropy_with_logits(model(x[valid]).ravel(), y[valid]).item()
            if cost < best:
                best_epoch = epoch
                best = cost
                best_parameters = {k: v.clone() for k, v in model.state_dict().items()}
            elif epoch - best_epoch >= 15:
                break
    model.load_state_dict(best_parameters)
    with torch.no_grad():
        p = model(x[test]).ravel().sigmoid().numpy()
    return {"selected_epoch": best_epoch, "test_auc": float(roc_auc_score(y[test], p))}


def evaluate(data, champions, seed):
    f, players, eligible, digest = read(data, champions, seed)
    test = f.test.to_numpy()
    triples = list(zip(f[0], f.patch, f.champion_type))
    factors = choice_factors((triples[k] for k in np.flatnonzero(~test)), rank=6, seed=seed)
    zero = np.zeros(6)
    embeddings = np.array(
        [np.concatenate([fs.get(v, zero) for fs, v in zip(factors, t)]) for t in triples]
    )
    # The original winner predictor includes same-match gameplay covariates.
    # Keep raw source columns as named positions because the release lacks a codebook.
    raw = np.column_stack(
        (
            f[[4, 8, 9, 10, 14, 15]].to_numpy(),
            f[7].eq(100).to_numpy(),
            pd.get_dummies(f.champion_type).to_numpy(),
        )
    )
    x = np.hstack((raw, embeddings))
    y = f[11].to_numpy()
    return {
        "record": 151,
        "source": "https://doi.org/10.7910/DVN/B0GRWX",
        "file_id": 3036290,
        "sha256": digest,
        "calendar_source": "https://www.justsad42.com/lolpatch/patches/",
        "classes_source": "https://ddragon.leagueoflegends.com/cdn/6.22.1/data/en_US/champion.json",
        "input_mode": "14 hash-pinned 1 MiB time windows"
        if data.is_dir()
        else "complete original release",
        "raw_players": players,
        "players_with_15_rows": eligible,
        "sampled_players": int(f[0].nunique()),
        "train_rows": int((~test).sum()),
        "test_rows": int(test.sum()),
        "patches": int(f.patch.nunique()),
        "types": sorted(f.champion_type.unique()),
        "seed": seed,
        "comparison": "Retrospective winner prediction; raw features include match duration and completed player statistics. Context inferred from release dates, primary Riot tags replace the original seven classes. Up to 512 players drawn from qualifying players; original training IDs, regional version and holdout unavailable.",
        "metrics": {
            "raw_network": fit_score(raw, y, test, seed),
            "nice_rank6": fit_score(x, y, test, seed),
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original", type=Path)
    p.add_argument("champions", type=Path)
    p.add_argument("--seed", type=int, default=71)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        result = evaluate(a.original, a.champions, a.seed)
    a.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
