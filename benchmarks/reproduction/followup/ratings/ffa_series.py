"""Run all eight released FFA ordering/update combinations through the paper's stopping rule."""

import argparse
import ast
import copy
import hashlib
import importlib.util
import json
import math
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import ndtr, roots_hermitenorm
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import ndcg_score

NODES, WEIGHTS = roots_hermitenorm(40)
WEIGHTS /= math.sqrt(2 * math.pi)


def probability(contestants):
    """Normal winner probabilities in standardized coordinates for equal unit real-skill SDs."""
    mu = np.array([p.mu for p in contestants])
    sd = np.array([p.phi for p in contestants])
    if len(mu) == 2:
        a = ndtr((mu[0] - mu[1]) / math.hypot(*sd))
        return [a, 1 - a]
    diff = (mu[:, None] - mu[None, :]) / sd[None, :]
    if not np.allclose(sd, sd[0]):
        raise ValueError("expected common outcome-generating standard deviation")
    # More than 14 SD between the two highest means implies <3e-23 upset probability.
    order = np.argsort(mu)
    if diff[order[-1], order[-2]] > 14:
        return (np.arange(len(mu)) == order[-1]).astype(float)
    cdf = ndtr(diff[:, :, None] + NODES[None, None, :])
    cdf[np.arange(len(mu)), np.arange(len(mu)), :] = 1
    values = np.prod(cdf, axis=1) @ WEIGHTS
    if abs(values.sum() - 1) > 1e-8:
        raise ArithmeticError("quadrature normalization")
    return values


def single(job):
    path, glicko, order, update, repetitions, scratch, tau = job
    spec = importlib.util.spec_from_file_location("glicko2_source", glicko)
    lib = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)
    original = ast.parse(path.read_text(encoding="utf-8-sig"))
    definitions = [node for node in original.body if isinstance(node, ast.FunctionDef)]
    scope = dict(
        np=np,
        ran=random,
        math=math,
        time=time,
        copy=copy,
        env=lib.Glicko2(tau=tau),
        WIN=lib.WIN,
        DRAW=lib.DRAW,
        LOSS=lib.LOSS,
        pearsonr=pearsonr,
        spearmanr=spearmanr,
        ndcg_score=ndcg_score,
    )
    exec(compile(ast.Module(definitions, []), str(path), "exec"), scope)
    scope["New_FFA_win_probability"] = probability
    scope["PairwiseMethod"] = scope[update + "Method"]
    if order == "weak":
        scope["NewMatchResults"] = scope["NewMatchResultsWithRandomLosers"]
    report = []
    for repeat in range(repetitions):
        players = scope["setup_glicko_sim"](250, repeat == 0)
        # Statistics frequency does not affect player selection or updating.
        *_, dummies = scope["RunGlickoFFASim"](players, 50, 1_000_001)
        real = [p["RS"] for p in players.values()]
        fitted = [p["Rating"].mu for p in players.values()]
        counts = [p["Count"] for p in players.values()]
        assert min(counts) >= 50
        report.append(
            dict(
                repetition=repeat + 1,
                minimum_count=min(counts),
                player_appearances=sum(counts),
                dummy_selections=int(dummies),
                pearson=float(pearsonr(real, fitted).statistic),
                spearman=float(spearmanr(real, fitted).statistic),
                ndcg=float(ndcg_score([real], [fitted])),
            )
        )
        journal = scratch / f"{order}-{update}.json"
        journal.write_text(json.dumps(report), encoding="utf8")
    return dict(order=order, update=update, runs=report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("notebook", type=Path)
    p.add_argument("glicko2", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--repetitions", type=int, default=25)
    p.add_argument("--tau", type=float, default=0.5)
    p.add_argument("--scratch", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.scratch.mkdir(parents=True, exist_ok=True)
    jobs = [
        (a.notebook, a.glicko2, o, u, a.repetitions, a.scratch, a.tau)
        for o in ("strong", "weak")
        for u in ("Pairwise", "Strict", "Gaps", "Casual")
    ]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        arms = list(pool.map(single, jobs))
    out = dict(
        notebook_sha256=hashlib.sha256(a.notebook.read_bytes()).hexdigest(),
        glicko2_sha256=hashlib.sha256(a.glicko2.read_bytes()).hexdigest(),
        players=250,
        minimum_games=50,
        tau=a.tau,
        arms=arms,
    )
    a.output.write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n"
    )
