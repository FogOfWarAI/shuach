"""Fit NICE and its raw-feature ablation on every eligible player for all six outcomes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

SHA = "991bb626c4fa584f291715755991fdc3f717b1f2de6ccab5a1aaa7cfec310eca"
CHAMP = "aa86293ed7f8460e1ebc2eb2191b62692f41f9c5aaac106a2c56efcc3992a1fd"
BASE = Path(__file__).resolve().parents[2] / "predictions"


def factors(ids, train, device):
    sizes = ids.max(axis=0) + 1
    coords, cnt = np.unique(ids[train], axis=0, return_counts=True)
    pairs, row = np.unique(coords[:, :2], axis=0, return_inverse=True)
    counts = np.zeros((len(pairs), sizes[2]), np.float32)
    counts[row, coords[:, 2]] = cnt
    target = torch.tensor(counts / counts.sum(1, keepdims=True), device=device)
    u, t, f = [nn.Parameter(torch.rand(int(n), 6, device=device) * 0.4 + 0.1) for n in sizes]
    a, b = torch.tensor(pairs.T, device=device)
    opt = torch.optim.Adam([u, t, f], lr=0.025)
    for _ in range(180):
        opt.zero_grad()
        loss = ((u[a] * t[b]) @ f.T - target).square().mean()
        loss.backward()
        opt.step()
        with torch.no_grad():
            for block in (u, t, f):
                block.clamp_(min=0)
    vectors = [p.detach().cpu().numpy()[ids[:, j]] for j, p in enumerate((u, t, f))]
    return np.concatenate(vectors, axis=1), float(loss.detach()), len(pairs)


def train_score(x, y, fold, binary, device):
    obs = np.isfinite(y)
    train, valid, test = [np.flatnonzero((fold == j) & obs) for j in range(3)]
    x = (x - x[train].mean(0)) / x[train].std(0).clip(0.001)
    scale = 1.0 if binary else float(y[train].std().clip(0.001))
    X = torch.as_tensor(x, dtype=torch.float32, device=device)
    Y = torch.as_tensor(y / scale, dtype=torch.float32, device=device)
    idx = torch.as_tensor(train, device=device)
    torch.manual_seed(151)
    layers = []
    n = x.shape[1]
    for width in (256, 128, 64, 32, 16, 8, 4, 2):
        layers.extend([nn.Linear(n, width), nn.LeakyReLU()])
        n = width
    layers.append(nn.Linear(n, 1))
    if not binary:
        # Positive output with the paper's final ReLU. A positive initial offset
        # keeps this narrow bottleneck from starting with a dead output.
        nn.init.constant_(layers[-1].bias, 1.0)
        layers.append(nn.ReLU())
    net = nn.Sequential(*layers).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=0.001, weight_decay=1e-7)
    loss = nn.functional.binary_cross_entropy_with_logits if binary else nn.functional.mse_loss
    best = np.inf
    for epoch in range(1, 9):
        net.train()
        for batch in idx[torch.randperm(len(idx), device=device)].split(2048):
            opt.zero_grad()
            loss(net(X[batch]).ravel(), Y[batch]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            value = float(loss(net(X[valid]).ravel(), Y[valid]))
        if value < best:
            best = value
            selected = epoch
            weights = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(weights)
    with torch.no_grad():
        p = net(X[test]).ravel().cpu().numpy() * scale
    metrics = {
        "epoch": selected,
        "train_rows": len(train),
        "validation_rows": len(valid),
        "test_rows": len(test),
    }
    if binary:
        metrics["auc"] = float(roc_auc_score(y[test], p))
    else:
        metrics["rmse"] = float(np.sqrt(np.mean((y[test] - p) ** 2)))
        metrics["nrmse_test_range"] = float(metrics["rmse"] / np.ptp(y[test]))
    return metrics


def evaluate(data, roster, device, classes=None, paper_inputs=False):
    with data.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
        if digest.hexdigest() != SHA or hashlib.sha256(roster.read_bytes()).hexdigest() != CHAMP:
            raise ValueError("Unexpected Dataverse or Riot input")
    counts = pd.read_csv(data, header=None, usecols=[0])[0].value_counts()
    eligible = counts[counts >= 15].index
    columns = [0, 1, 2, 4, 5, 6, 7, 8, 9, 11, 18]
    f = pd.concat(
        [
            a.loc[a[0].isin(eligible)]
            for a in pd.read_csv(data, header=None, usecols=columns, chunksize=200000)
        ],
        ignore_index=True,
    ).dropna()
    f = f.sort_values([0, 2, 1]).reset_index(drop=True)
    roster = json.loads(roster.read_text())["data"]
    types = {int(c["key"]): c["tags"][0] for c in roster.values()}
    if classes is not None:
        assignment = json.loads(classes.read_text(encoding="utf8"))["primary_class_by_riot_id"]
        types = {int(k): v for k, v in assignment.items()}
    kind = f[6].map(types)
    if kind.isna().any() or not set(f[11]).issubset({0, 1}):
        raise ValueError("Unexpected champion or label")
    day = f[2].str[:10].to_numpy()
    calendar = pd.read_csv(BASE / "patch-dates.csv", dtype=str)
    version = np.searchsorted(calendar.date.to_numpy(), day, side="right") - 1
    if min(version) < 0:
        raise ValueError("Missing calendar coverage")
    ids = np.column_stack([pd.factorize(a, sort=True)[0] for a in (f[0], version, kind)])
    rng = np.random.default_rng(71)
    fold = np.zeros(len(f), dtype=int)
    for rows in f.groupby(0, sort=False).indices.values():
        v = rng.permutation(rows)
        ntest = max(1, round(0.2 * len(v)))
        fold[v[:ntest]] = 2
        fold[v[ntest : ntest + max(1, round(0.08 * len(v)))]] = 1
    torch.manual_seed(71)
    embedding, cost, npairs = factors(ids, fold == 0, device)
    start = pd.to_datetime(f[2], format="mixed").astype("datetime64[s]").astype("int64").to_numpy()
    gap = np.roll(start, -1) - start - f[4].to_numpy()
    session = (gap >= 900).astype(float)
    last = f[0].ne(f[0].shift(-1)).to_numpy()
    session[last] = np.nan
    # Opposing team deaths bound champion kills; own teammates' kills bound
    # assists. These checks are recorded by nice_schema.py on the full source.
    k, d, a = [f[i].to_numpy(dtype=float) for i in (18, 9, 8)]
    kda = (k + a) / (d + 1)
    ys = {
        "win": f[11].to_numpy(),
        "session_end": session,
        "kills": k,
        "deaths": d,
        "assists": a,
        "kda": kda,
    }
    # Release col. 5 has multiple values (map ID); role and lane are unavailable.
    raw_columns = [f[4], start - start.min(), pd.get_dummies(f[5]), pd.get_dummies(kind)]
    if not paper_inputs:
        raw_columns.insert(1, f[7].eq(100))
    raw = np.column_stack(raw_columns)
    win_context = [] if paper_inputs else [f[11]]
    aux = {
        "win": [k, d, a, kda],
        "session_end": [k, d, a, kda, *win_context],
        "kills": [d, a, *win_context],
        "deaths": [k, a, *win_context],
        "assists": [k, d, *win_context],
        "kda": win_context,
    }
    result = {}
    for name, y in ys.items():
        x = np.column_stack([raw, *aux[name]]).astype(np.float32)
        result[name] = {
            v: train_score(design, y, fold, name in ("win", "session_end"), device)
            for v, design in (("raw", x), ("nice_rank6", np.column_stack([x, embedding])))
        }
        print(name, result[name], flush=True)
    return {
        "record": 151,
        "zero_based_columns": {"kills": 18, "deaths": 9, "assists": 8, "winner": 11},
        "source": "https://doi.org/10.7910/DVN/B0GRWX",
        "source_sha256": SHA,
        "eligible_players": len(eligible),
        "players": int(f[0].nunique()),
        "rows": len(f),
        "patches": int(len(set(version))),
        "types": sorted(kind.unique()),
        "observed_training_player_patch_pairs": npairs,
        "cp_mse": cost,
        "paper_inputs": paper_inputs,
        "classification": "Reconstructed 2016 seven-class list with exact published class margins"
        if classes
        else "Six Riot Data Dragon tags",
        "limits": "Individual author assignments, regional patch dates, supplied folds and role/lane fields unavailable. Right-censor each player's final session. Retrospective inputs. Eight epochs per DNN and rank-six masked CP via projected Adam.",
        "metrics": result,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("data", "roster", "output"):
        p.add_argument(field, type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--classes", type=Path)
    p.add_argument(
        "--paper-inputs",
        action="store_true",
        help="Exclude side and same-match winner from predictors",
    )
    a = p.parse_args()
    a.output.write_text(
        json.dumps(evaluate(a.data, a.roster, a.device, a.classes, a.paper_inputs), indent=2)
        + "\n",
        encoding="utf8",
    )
