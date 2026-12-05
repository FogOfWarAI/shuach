"""Estimate decision and execution skill separately in a controlled, synthetic game task."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr, softmax
from scipy.stats import spearmanr

SIGMA = np.geomspace(0.18, 2.4, 49)
CHOICE = np.linspace(0.35, 0.99, 49)


def event_rates(width, mode, choice, sigma):
    """A correct choice aims at the center of [-width,width], a wrong one at 3*width."""
    correct = 2 * ndtr(width / sigma) - 1
    wrong = ndtr(-2 * width / sigma) - ndtr(-4 * width / sigma)
    return np.where(
        mode == 0, choice, np.where(mode == 1, correct, choice * correct + (1 - choice) * wrong)
    )


def observations(rng, n, choice, sigma):
    mode = np.tile(np.arange(3), n)
    width = rng.choice([0.5, 1.0, 1.5], len(mode))
    decision = rng.random(len(mode)) < choice
    aimed = np.where((mode == 1) | decision, 0, 3 * width)
    actual = aimed + rng.normal(0, sigma, len(mode))
    outcome = np.where(mode == 0, decision, np.abs(actual) <= width)
    return mode, width, outcome, actual


def estimate(mode, width, y, motor_controls):
    prob = event_rates(
        width[:, None, None], mode[:, None, None], CHOICE[None, :, None], SIGMA[None, None, :]
    )
    # Uniform grid prior over decision probability and log execution scale.
    likelihood = np.where(y[:, None, None], prob, 1 - prob)
    logp = np.log(np.clip(likelihood, 1e-15, 1)).sum(0)
    posterior = softmax(logp.ravel()).reshape(len(CHOICE), len(SIGMA))
    # Intended displacement is known for the motor-only trials, giving continuous errors.
    log_motor = -len(motor_controls) * np.log(SIGMA) - np.square(motor_controls).sum() / (
        2 * SIGMA**2
    )
    motor = softmax(log_motor)
    return posterior, float(motor @ SIGMA)


def simulate(players, seed):
    rng = np.random.default_rng(seed)
    sigma_truth = []
    choice_truth = []
    estimates = {k: [] for k in ["all_probes", "joint_only_30", "joint_only_90"]}
    execution = []
    errors = {
        k: np.zeros(3)
        for k in [
            "pooled_success",
            "all_probes",
            "joint_only_30",
            "joint_only_90",
            "known_parameters",
        ]
    }
    for _ in range(players):
        choice = rng.uniform(0.4, 0.96)
        sigma = np.exp(rng.uniform(np.log(0.24), np.log(2)))
        choice_truth.append(choice)
        sigma_truth.append(sigma)
        mode, w, y, actual = observations(rng, 90, choice, sigma)
        m2, w2, y2, _ = observations(rng, 75, choice, sigma)
        forecasts = {
            "known_parameters": event_rates(w2, m2, choice, sigma),
            "pooled_success": np.full(len(m2), (y[:90].sum() + 1) / (90 + 2)),
        }
        first_90 = np.arange(len(y)) < 90
        for tag, mask in [
            ("all_probes", first_90),
            ("joint_only_30", first_90 & (mode == 2)),
            ("joint_only_90", mode == 2),
        ]:
            post, motor = estimate(mode[mask], w[mask], y[mask], actual[first_90 & (mode == 1)])
            estimates[tag].append([float(post.sum(1) @ CHOICE), float(post.sum(0) @ SIGMA)])
            if tag == "all_probes":
                execution.append(motor)
            probabilities = event_rates(
                w2[:, None, None], m2[:, None, None], CHOICE[None, :, None], SIGMA[None, None, :]
            )
            forecasts[tag] = np.sum(probabilities * post, axis=(1, 2))
        for tag, p in forecasts.items():
            nll = -np.log(np.clip(np.where(y2, p, 1 - p), 1e-15, 1))
            errors[tag] += [nll[m2 == j].mean() for j in range(3)]
    summary = {}
    for k, points in estimates.items():
        a = np.array(points)
        summary[k] = {
            "choice_mae": float(np.abs(a[:, 0] - choice_truth).mean()),
            "execution_scale_mae": float(np.abs(a[:, 1] - sigma_truth).mean()),
            "choice_rank_correlation": float(spearmanr(a[:, 0], choice_truth).statistic),
            "execution_rank_correlation": float(spearmanr(a[:, 1], sigma_truth).statistic),
        }
    return {
        "sources": [
            "https://doi.org/10.1609/aaai.v33i01.33016014",
            "https://doi.org/10.1145/3341215.3356310",
        ],
        "players": players,
        "seed": seed,
        "training_trials_per_mode": 30,
        "test_trials_per_mode": 75,
        "test_trials": int(players * 225),
        "log_loss_by_mode": {
            k: dict(zip(["decision_only", "execution_only", "joint"], (v / players).tolist()))
            for k, v in errors.items()
        },
        "parameter_recovery": summary,
        "known_aim_gaussian_scale_mae": float(np.abs(np.array(execution) - sigma_truth).mean()),
        "scope": "Synthetic game measurements with independently sampled decision proficiency and Gaussian movement noise, three target widths and held-out actions. Dedicated probes expose intended actions or abstract choices. Joint-only controls use 30 or 90 observations. The 90-observation control matches the total number of trials for the three dedicated probes. Numbers do not identify real players' intentions, reproduce the authors' domain or validate human motor skill.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--players", type=int, default=192)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.write_text(
        json.dumps(simulate(a.players, 163172), indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
