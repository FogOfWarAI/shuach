"""Reproduce Glickman's 1999 Table 1 weighted-bootstrap coverage experiment."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, ndtri

from gamematch.models.ratings import GlickoDuel


def simulate(n, repetitions, seed):
    rng = np.random.default_rng(seed)
    q = GlickoDuel.q
    coverage = []
    for _ in range(repetitions):
        means = rng.normal(1500, 100, n)
        # E[1/chi2(10)] = 1/8, so the opponent SD has mean 50.
        sd = 400 / rng.chisquare(10, n)
        player = rng.normal(1500, 100)
        result = rng.random(n) < expit(q * (player - rng.normal(means, sd)))
        slope = q * np.array([GlickoDuel._weight(s) for s in sd])
        p = expit(slope * (1500 - means))
        posterior_var = 1 / (1 / 100**2 + (slope**2 * p * (1 - p)).sum())
        posterior_mean = 1500 + posterior_var * (slope * (result - p)).sum()

        draws = rng.normal(1500, 100, 10000)
        odds = np.exp(q * (draws - 1500))[:, None]
        weights = np.ones(len(draws))
        for mu, s, w in zip(means, sd, result):
            opponents = np.exp(q * (rng.normal(mu, s, 50) - 1500))
            probability = (odds / (odds + opponents)).mean(axis=1)
            weights *= probability if w else 1 - probability
        sample = rng.choice(draws, size=500, replace=False, p=weights / weights.sum())
        z = np.abs(sample - posterior_mean) / np.sqrt(posterior_var)
        coverage.append([(z < ndtri(0.75)).mean(), (z < ndtri(0.975)).mean()])
    return {
        "opponents": n,
        "replications": repetitions,
        "theta_draws": 10000,
        "opponent_draws": 50,
        "posterior_sample": 500,
        "rng_seed": seed,
        "mean_coverage": np.mean(coverage, axis=0).tolist(),
        "central_95_intervals": np.quantile(coverage, [0.025, 0.975], axis=0).T.tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opponents", type=int, nargs="+", default=[4])
    parser.add_argument("--repetitions", type=int, default=500)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = [simulate(n, args.repetitions, 20261206 + n) for n in args.opponents]
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
