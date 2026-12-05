"""Validate the multi-team EP updates against the public TrueSkill implementation."""

import argparse
import json
from pathlib import Path

import numpy as np
import trueskill
from pubg_ratings import performance_posterior


def evaluate():
    rng = np.random.default_rng(947)
    env = trueskill.TrueSkill(beta=4.16, tau=0.833, draw_probability=0.1, backend="scipy")
    worst = [0.0, 0.0]
    cases = 0
    for teams in (2, 5, 12, 48):
        for size in (1, 2, 5):
            for ties in (False, True):
                mu = rng.normal(25, 2, (teams, size))
                sigma = rng.uniform(3, 9, (teams, size))
                ranks = rng.permutation(teams) // (2 if ties else 1)
                ratings = [
                    tuple(env.Rating(m, s) for m, s in zip(ms, ss)) for ms, ss in zip(mu, sigma)
                ]
                reference = env.rate(ratings, ranks=ranks.tolist(), min_delta=1e-5)
                var = sigma**2 + env.tau**2
                perf = var.sum(1) + size * env.beta**2
                new_mu, new_var = performance_posterior(
                    mu.sum(1), perf, ranks, 0.12566134685507416 * np.sqrt(2 * size) * env.beta
                )
                coef = var / perf[:, None]
                estimate = mu + coef * (new_mu - mu.sum(1))[:, None]
                sd = np.sqrt(var + coef**2 * (new_var - perf)[:, None])
                worst[0] = max(
                    worst[0],
                    float(np.max(abs(estimate - np.array([[r.mu for r in t] for t in reference])))),
                )
                worst[1] = max(
                    worst[1],
                    float(np.max(abs(sd - np.array([[r.sigma for r in t] for t in reference])))),
                )
                cases += 1
    if max(worst) > 1e-3:
        raise ValueError(f"unexpected posterior error {worst}")
    return {
        "cases": cases,
        "seed": 947,
        "reference": "trueskill " + trueskill.__version__,
        "max_absolute_mu_error": worst[0],
        "max_absolute_sigma_error": worst[1],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(evaluate(), indent=2) + "\n", encoding="utf8", newline="\n")
