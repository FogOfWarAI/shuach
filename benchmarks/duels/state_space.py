"""Frozen three-way skill forecasts on the January 2013 Lichess cohorts."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from lichess import day_interval, load
from scipy.special import ndtri

from gamematch.models.state_space import DiscreteSkillFilter, ParticleSkillFilter


def evaluate(archive, clock):
    games, _ = load(archive, clock)
    train = [g for g in games if g.stamp[:10] < "2013.01.21"]
    test = [g for g in games if g.stamp[:10] >= "2013.01.22"]
    counts = Counter(g.outcome for g in train)
    prior = np.array([counts[i] / len(train) for i in range(3)])
    # Match the equal-skill draw rate to observed training draws.
    margin = float(ndtri((1 + prior[1]) / 2))
    y = np.array([g.outcome for g in test])
    dates = np.array([g.stamp[:10] for g in test])
    base_loss = -np.log(prior[y])
    experiments = {}

    def arguments(g):
        return g.teams[0][0], g.teams[1][0], int(g.stamp[8:10])

    models = [("discrete_hmm", DiscreteSkillFilter(margin=margin))]
    for seed in (0, 1, 2):
        models.append(
            (f"local_smc_seed_{seed}", ParticleSkillFilter(particles=64, margin=margin, seed=seed))
        )
    for name, model in models:
        for g in train:
            model.update(*arguments(g), g.outcome)
        p = np.array([model.probabilities(*arguments(g)) for g in test])
        log_losses = -np.log(p[np.arange(len(y)), y].clip(min=1e-15))
        experiments[name] = {
            "log_loss": float(log_losses.mean()),
            "brier_sum_three_classes": float(((p - np.eye(3)[y]) ** 2).sum(1).mean()),
            "mean_squared_score_error": float(np.mean((p[:, 2] + p[:, 1] / 2 - y / 2) ** 2)),
            "paired_log_loss_minus_training_prior": day_interval(dates, log_losses - base_loss),
        }
    return {
        "clock": clock,
        "train": len(train),
        "test": len(test),
        "draw_margin": margin,
        "training_frequencies": prior.tolist(),
        "baseline_log_loss": float(base_loss.mean()),
        "drift_sd_per_sqrt_day": 0.03,
        "smc_particles": 64,
        "hmm_bins": 33,
        "hmm_grid_spacing": 0.25,
        "models": experiments,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    result = [evaluate(args.archive, clock) for clock in ("180+0", "300+0")]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
