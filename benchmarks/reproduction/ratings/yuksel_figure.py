"""Figure 1(b): fixed newcomer, uniform known opponents, 1,000 Elo-generated games."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import expit, log_ndtr, ndtri

from gamematch.models.ratings import GlickoDuel
from gamematch.models.yuksel import Q, YukselDuel, _State


def known_opponent_trueskill(state, opponent, win, gamma, beta):
    # Scalar one-game TrueSkill update conditioned on a decisive outcome.
    # The known opponent has zero skill variance. Both performances have variance beta**2.
    rating, variance = state
    variance += gamma**2
    scale = math.sqrt(variance + 2 * beta**2)
    margin = math.sqrt(2) * beta * ndtri(0.55)  # standard 10% draw margin
    sign = 1 if win else -1
    t = (sign * (rating - opponent) - margin) / scale
    v = math.exp(-0.5 * t**2 - 0.5 * math.log(2 * math.pi) - log_ndtr(t))
    return rating + sign * variance * v / scale, variance * (1 - variance * v * (v + t) / scale**2)


def evaluate(repetitions):
    errors = defaultdict(list)
    trajectories = {}
    milestones = [10, 50, 100, 250, 500, 1000]
    for seed in range(repetitions):
        rng = np.random.default_rng(seed)
        model = YukselDuel(zero_sum=False)
        estimate = 1500.0
        fast_elo = estimate
        glicko = GlickoDuel()
        glicko_states = {drift: (estimate, 350.0) for drift in (0, 6)}
        # Match the variance of the Elo logistic difference to two Gaussian performances.
        beta = math.pi / (math.sqrt(6) * Q)
        ts_states = {gamma: (estimate, (2 * beta) ** 2) for gamma in (5, 0)}
        series = defaultdict(list)
        for _ in range(1000):
            opponent = float(rng.uniform(1750, 2250))
            win = int(rng.random() < expit(Q * (2000 - opponent)))
            model.ratings["known"] = _State(rating=opponent - 1500, mean=opponent - 1500)
            model.update((["new"], ["known"]), 2 * win)
            estimate += 24 * (win - expit(Q * (estimate - opponent)))
            series["yuksel"].append(1500 + model.ratings["new"].rating)
            series["elo_k24"].append(estimate)
            fast_elo += 40 * (win - expit(Q * (fast_elo - opponent)))
            series["supplement_elo_k40"].append(fast_elo)
            for drift, (rating, rd) in glicko_states.items():
                prior = rating, min(350.0, math.hypot(rd, drift))
                updated = glicko._posterior(prior, (opponent, 0), win)
                glicko_states[drift] = updated
                series["glicko" if drift == 0 else "supplement_glicko"].append(updated[0])
            for gamma, state in ts_states.items():
                updated = known_opponent_trueskill(state, opponent, win, gamma, beta)
                ts_states[gamma] = updated
                series["trueskill" if gamma else "supplement_trueskill"].append(updated[0])
        for name, values in series.items():
            err = np.asarray(values) - 2000
            errors[name].append(abs(err[np.asarray(milestones) - 1]))
        if seed == 0:
            trajectories = {
                name: [values[i - 1] for i in milestones] for name, values in series.items()
            }
    return {
        "source": "https://doi.org/10.1145/3651303",
        "figure": "1(b), four main methods and three alternative parameters",
        "supplement": "https://www.cemyuksel.com/research/matchmaking/i3d2024-matchmaking-supplemental.pdf",
        "known_opponent_sd": 0,
        "glicko_prior_sd": 350,
        "glicko_period_drift_sd": [0, 6],
        "trueskill_assumptions": {
            "beta": beta,
            "prior_sd": 2 * beta,
            "gamma": [5, 0],
            "draw_probability": 0.1,
            "conversion": "match the variance of Gaussian and Elo-logistic performance differences",
        },
        "true": 2000,
        "initial": 1500,
        "opponent_range": [1750, 2250],
        "games_per_run": 1000,
        "repetitions": repetitions,
        "milestones": milestones,
        "seed_zero_estimates": trajectories,
        "mean_abs_errors": {
            name: np.mean(values, axis=0).tolist() for name, values in errors.items()
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repetitions", type=int, default=50)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(
        json.dumps(evaluate(args.repetitions), indent=2) + "\n", encoding="utf-8"
    )
