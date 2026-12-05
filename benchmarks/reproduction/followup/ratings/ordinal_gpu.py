"""Kuhn payoff reconstruction on CUDA with the original CPU initialization and permutation stream."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from gamematch.models.ordinal_potential import _DiskNetwork


def setup(payoffs, seed):
    n = len(payoffs)
    i, j = np.triu_indices(n, 1)
    picked = np.random.default_rng(seed).choice(len(i), round(0.1 * len(i)), replace=False)
    test = np.zeros_like(payoffs, dtype=bool)
    test[i[picked], j[picked]] = test[j[picked], i[picked]] = True
    input_matrix = torch.tensor(np.where(test, 0, payoffs), dtype=torch.float32)
    known = torch.from_numpy(~test & ~np.eye(n, dtype=bool)).flatten().nonzero().flatten()
    torch.manual_seed(seed)
    net = _DiskNetwork(n, 3, 3, 200, True)
    for layer in net.modules():
        if isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
    return net, input_matrix, known, test


def compact_forward(model, x, upper, index):
    outputs = model.disk(x).T
    axes = []
    d = x.new_zeros(x.shape)
    for first in (2, 4, 6):
        pair = []
        for v in outputs[first : first + 2]:
            for axis in axes:
                v = v - torch.dot(v, axis) * axis
            pair.append(v)
            axes.append(nn.functional.normalize(v, dim=0))
        d = d + (torch.outer(*pair) - torch.outer(pair[1], pair[0]))
    mag = d.flatten().index_select(0, upper).abs().unsqueeze(1)
    basis = torch.tanh((model.basis(mag) - model.basis(mag.new_zeros((1, 1)))).abs())
    return d, d.sign().unsqueeze(2) * basis.index_select(0, index).reshape(len(x), len(x), 3)


def objective(d, candidates, indices, target, perm):
    observed = d.flatten().index_select(0, indices)
    basis = candidates.flatten(0, 1).index_select(0, indices)
    reconstruction = (basis - target[:, None]).square().min(dim=1).values.mean() / 4
    denom = (observed.abs().mean() * target.abs().mean()).clamp_min(1e-8)
    mismatch = (-observed * target).clamp_min(0) + observed.square() * (target == 0)
    delta = (observed - observed[perm])[:, None] * (basis - basis[perm])
    monotonicity = (-delta).clamp_min(0).mean() / delta.abs().mean().clamp_min(1e-8)
    return reconstruction + 10 * mismatch.mean() / denom + 1000 * monotonicity


def triangle(n, device):
    i, j = np.triu_indices(n)
    ref = np.empty((n, n), dtype=np.int64)
    ref[i, j] = ref[j, i] = np.arange(len(i))
    return torch.tensor(i * n + j, device=device), torch.tensor(ref.flatten(), device=device)


def crosscheck(p, seed):
    net, x, ix, _ = setup(p, seed)
    perm = torch.randperm(len(ix))
    y = x.flatten()[ix]
    _, _, _, d, v = net(x)
    loss = objective(d, v, ix, y, perm)
    loss.backward()
    g = torch.cat([layer.grad.flatten() for layer in net.parameters()])
    from copy import deepcopy

    other = deepcopy(net).cuda()
    other.zero_grad()
    d2, v2 = compact_forward(other, x.cuda(), *triangle(len(x), "cuda"))
    loss2 = objective(d2, v2, ix.cuda(), y.cuda(), perm.cuda())
    loss2.backward()
    g2 = torch.cat([layer.grad.flatten() for layer in other.parameters()]).cpu()
    report = {
        "seed": seed,
        "max_latent_delta": float((d.detach() - d2.detach().cpu()).abs().max()),
        "max_basis_delta": float((v.detach() - v2.detach().cpu()).abs().max()),
        "loss_cpu": loss.item(),
        "loss_gpu": loss2.item(),
        "gradient_relative_l2": float((g - g2).norm() / g.norm()),
    }
    if (
        report["max_latent_delta"] > 1e-5
        or report["max_basis_delta"] > 1e-5
        or report["gradient_relative_l2"] > 5e-3
    ):
        raise ValueError(report)
    return report


def train(p, seed, epochs):
    model, x, idx, test = setup(p, seed)
    model = model.cuda()
    x, idx = x.cuda(), idx.cuda()
    y = x.flatten().index_select(0, idx)
    ij, inverse = triangle(len(p), "cuda")
    perm = torch.empty(len(idx), dtype=torch.int64, device="cuda")
    lr = torch.tensor(1e-4, device="cuda")
    opt = torch.optim.Adam(model.parameters(), lr=lr, capturable=True, foreach=False)

    def step():
        opt.zero_grad(set_to_none=True)
        d, v = compact_forward(model, x, ij, inverse)
        loss = objective(d, v, idx, y, perm)
        loss.backward()
        opt.step()

    # Start with one actual iteration to allocate optimizer state before graph capture.
    perm.copy_(torch.randperm(len(idx)))
    step()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    started = time.perf_counter()
    for epoch in range(1, epochs):
        if epoch == 2000:
            lr.fill_(5e-6)
        perm.copy_(torch.randperm(len(idx)), non_blocking=True)
        graph.replay()
        if (epoch + 1) % 5000 == 0:
            torch.cuda.synchronize()
            print(
                f"seed {seed}, {epoch + 1}/{epochs}, {time.perf_counter() - started:.1f}s",
                flush=True,
            )
    with torch.no_grad():
        d, v = compact_forward(model, x, ij, inverse)
        latent = d.cpu().numpy()
        basis = v.cpu().numpy()
    seen = ~test & ~np.eye(len(p), dtype=bool)
    labels = abs(basis[seen] - p[seen, None]).argmin(axis=1)
    unique, ids = np.unique(abs(latent[seen]), return_inverse=True)
    votes = np.zeros((len(unique), 3))
    np.add.at(votes, (ids, labels), 1)
    weights = votes / votes.sum(axis=1, keepdims=True)
    query = abs(latent)
    right = np.searchsorted(unique, query).clip(0, len(unique) - 1)
    left = (right - 1).clip(0)
    selected = np.where(abs(query - unique[left]) <= abs(query - unique[right]), left, right)
    predicted = (basis * weights[selected]).sum(axis=-1)
    rowmean = np.nanmean(np.where(seen, p, np.nan), axis=1)
    row = {"seed": seed, "withheld_unordered_pairs": int(test.sum() // 2)}
    for name, scores in (("ordinal", predicted), ("row_mean", rowmean[:, None] - rowmean[None, :])):
        row[name] = {}
        for label, m in (("train", ~test), ("test", test), ("all", np.ones_like(test))):
            valid = m & (p != 0)
            row[name][label] = {
                "pairs": int(valid.sum()),
                "sign_accuracy": float(np.mean(np.sign(scores[valid]) == np.sign(p[valid]))),
            }
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("matrix", type=Path)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--epochs", type=int, default=60000)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    data = np.load(a.matrix, allow_pickle=False)
    report = {
        "matrix": a.matrix.name,
        "sha256": hashlib.sha256(a.matrix.read_bytes()).hexdigest(),
        "players": len(data),
        "epochs": a.epochs,
        "paper_epochs": 60000,
        "components": 3,
        "bases": 3,
        "hidden": 200,
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "float32_tf32": False,
        "crosschecks": [],
        "results": [],
    }
    for seed in a.seeds:
        check = crosscheck(data, seed)
        report["crosschecks"].append(check)
        print(check, flush=True)
        report["results"].append(train(data, seed, a.epochs))
        a.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
