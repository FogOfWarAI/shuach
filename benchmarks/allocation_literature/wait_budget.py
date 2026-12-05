"""Monotone wait forecasts and budgeted policy evaluation with known latent success."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from sklearn.metrics import log_loss

from gamematch.matching.pool_models import MonotoneWaitPredictor
from gamematch.matching.wait_budget import plan_waits


def evaluate(seed, heterogeneous):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    history = rng.normal(size=(8192, 5, 3)).astype(np.float32)
    waits = np.array([1, 2, 4, 8])
    base = .6*history[:, -1, 0] - .3*history[:, :, 1].mean(1)
    slope = (.1+2.8*expit(3*history[:, -1, 2]) if heterogeneous
             else .7+.5*expit(history[:, -1, 2]))
    truth = expit(base[:, None]-1+slope[:, None]*np.log(waits))
    choice = rng.integers(4, size=len(truth))
    label = (rng.random(len(truth)) < truth[np.arange(len(truth)), choice]).astype(np.float32)
    train = 6144
    x, y, a = torch.tensor(history), torch.tensor(label), torch.tensor(choice)
    model = MonotoneWaitPredictor(3, 5, 4)
    opt = torch.optim.Adam(model.parameters(), lr=.002)
    for _ in range(12):
        for idx in torch.randperm(train).split(128):
            logit = model(x[idx]).gather(1, a[idx, None]).squeeze(1)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    with torch.inference_mode():
        p = model(x[train:]).sigmoid().numpy()
    marginal = np.array([label[:train][choice[:train] == j].mean() for j in range(4)])
    cost = .025
    out = {"predicted_plan": [], "constant_two": [], "oracle_plan": [], "dual_gap": []}
    for estimated, target in zip(p.reshape(-1, 8, 4), truth[train:].reshape(-1, 8, 4)):
        solved = plan_waits(estimated, waits, 16, change_cost=cost)
        oracle = plan_waits(target, waits, 16, change_cost=cost)
        for key, path in (("predicted_plan", solved["choice"]), ("constant_two", [1]*8),
                          ("oracle_plan", oracle["choice"])):
            out[key].append(target[np.arange(8), path].sum() - cost*(np.diff(path) != 0).sum())
        out["dual_gap"].append(solved["dual_upper_bound"]-solved["objective"])
    return {"seed": seed, "heterogeneous_wait_effects": heterogeneous,
            "training_logged_actions": train, "heldout_logged_actions": len(p),
            "cohorts_per_plan": 8, "plans": len(out["dual_gap"]),
            "heldout_logloss": log_loss(label[train:], p[np.arange(len(p)), choice[train:]]),
            "timeout_only_logloss": log_loss(label[train:], marginal[choice[train:]]),
            "monotonicity_violations": int((np.diff(p, axis=1) < 0).sum()),
            "means": {k: np.mean(v) for k,v in out.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps([evaluate(s, different) for different in (False, True)
                                       for s in (12, 25, 48)], indent=2)+"\n",
                           encoding="utf-8", newline="\n")
