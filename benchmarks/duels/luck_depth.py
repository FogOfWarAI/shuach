"""Decisive-match replication of the luck/depth observation model, frozen test period."""

import argparse
import json
from pathlib import Path

import numpy as np
from lichess import day_interval, load
from sklearn.metrics import log_loss

from gamematch.models.luck_depth import LuckDepth
from gamematch.models.ratings import TeamElo


def evaluate(archive, clock):
    games, _ = load(archive, clock)
    train = [g for g in games if g.stamp[:10] < "2013.01.21" and g.outcome != 1]
    test = [g for g in games if g.stamp[:10] >= "2013.01.22" and g.outcome != 1]
    pairs = [(g.teams[0][0], g.teams[1][0]) for g in test]
    winners = []
    elo = TeamElo()
    for g in train:
        elo.update(g.teams, g.outcome)
        pair = tuple(t[0] for t in g.teams)
        winners.append(pair if g.outcome == 2 else pair[::-1])
    y = np.array([g.outcome == 2 for g in test])
    p0 = 1 / (1 + np.exp(-np.array([elo.features(g.teams) for g in test])))
    samples, pred, rates = [], [], []
    for seed in (1, 2, 3, 4):
        m = LuckDepth().fit(winners, seed=seed, warmup=500, draws=1400)
        samples.append(np.stack([m.alpha, m.beta]))
        pred.append(m.probabilities(pairs))
        rates.append(m.acceptance)
    samples = np.array(samples)
    n = samples.shape[-1]
    within = samples.var(-1, ddof=1).mean(0)
    between = samples.mean(-1).var(0, ddof=1)
    rhat = np.sqrt((n - 1) / n + between / within)
    report = {}
    for j, name in enumerate(("luck", "depth")):
        report[name] = {
            "mean": float(samples[:, j].mean()),
            "classical_rhat": float(rhat[j]),
            "credible_95": np.quantile(samples[:, j], [0.025, 0.975]).tolist(),
        }
    p = np.mean(pred, axis=0)
    delta = -np.log(np.where(y, p, 1 - p)) + np.log(np.where(y, p0, 1 - p0))
    return {
        "clock": clock,
        "decisive_train": len(train),
        "decisive_test": len(test),
        "log_loss": float(log_loss(y, p)),
        "elo_log_loss": float(log_loss(y, p0)),
        "paired_loss_minus_elo": day_interval([g.stamp[:10] for g in test], delta),
        "hmc_acceptance": rates,
        **report,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    report = [evaluate(args.archive, clock) for clock in ("180+0", "300+0")]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
