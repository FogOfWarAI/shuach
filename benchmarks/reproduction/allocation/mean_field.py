"""Nozawa (2025), Section 4: particle convergence, fixed points and invariance."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq


def transition(r, gain, eta, scale, persistence=0.99, variance=1.0):
    retained = scale**2 * ((1 - gain) ** 2 + gain**2 + 2 * gain * (1 - gain) * eta)
    innovation = gain**2 * (variance + 2 * (1 - eta * r * r))
    cross = 2 * gain * (1 - 2 * gain) * (1 - eta) * r * scale
    covariance = r * scale * (1 - gain * (1 - eta)) + gain * (1 - eta * r * r)
    return persistence * covariance / np.sqrt(retained + innovation + cross)


def particles(n, seed):
    rng = np.random.default_rng(seed)
    skill = rng.standard_normal(n)
    skill = (skill - skill.mean()) / skill.std()
    rating = rng.standard_normal(n)
    rating -= rating.mean() + skill * np.mean(rating * skill)
    rating /= rating.std()
    estimate, limit = [], []
    r = 0.0
    for _ in range(50):
        rating /= rating.std()
        a, b = np.split(rng.permutation(n), 2)
        # Eq. 3 with eta=0 pairs a random normal ordering with sorted ratings.
        a = a[np.argsort(rng.normal(size=n // 2))]
        b = b[np.argsort(rating[b])]
        residual = skill[a] - skill[b] + rng.normal(size=n // 2) - (rating[a] - rating[b])
        rating[a] += 0.1 * residual
        rating[b] -= 0.1 * residual
        skill = 0.99 * skill + np.sqrt(1 - 0.99**2) * rng.normal(size=n)
        r = transition(r, 0.1, 0.0, 1.0)
        limit.append(r)
        estimate.append(np.corrcoef(skill, rating)[0, 1])
    return np.sqrt(np.mean((np.array(limit) - estimate) ** 2)), estimate


def run():
    sizes = [10, 100, 1000, 10000, 100000]
    # The paper does not publish RNG seeds. Preserve per-seed variation.
    errors, paths = {}, {}
    for n in sizes:
        trials = [particles(n, seed) for seed in (1, 2, 3, 4, 5)]
        errors[n] = [x[0] for x in trials]
        paths[n] = trials[0][1]
    tail = sizes[-3:]
    slope = np.polyfit(np.log(tail), np.log([np.mean(errors[n]) for n in tail]), 1)[0]
    variance = np.linspace(0.01, 5.0, 101)
    fixed = {}
    for persistence in (1.0, 0.995, 0.99, 0.95):
        fixed[persistence] = []
        for v in variance:

            def gap(r):
                return persistence * np.sqrt(r * r + (1 - r * r) ** 2 / (v + 2 * (1 - r * r))) - r

            fixed[persistence].append(1.0 if persistence == 1.0 else brentq(gap, 0.0, 1.0))
    trajectories = {}
    for eta in (0.0, 0.5, 0.9):
        for policy in ("fixed", "optimal"):
            r = 0.1
            history = [r]
            for _ in range(15):
                scale = r if policy == "optimal" else 1.0
                # With scale fixed, maximize eq. 9 over gain by the quotient rule.
                a = r * scale
                b = 1 - eta * r * r - a * (1 - eta)
                c = scale * scale
                d = 2 * (1 - eta) * (r * scale - c)
                e = 2 * c * (1 - eta) + 1 + 2 * (1 - eta * r * r) - 4 * r * scale * (1 - eta)
                gain = (2 * b * c - a * d) / (2 * a * e - b * d)
                r = transition(r, gain, eta, scale)
                history.append(r)
            trajectories[f"{policy}_{eta}"] = history
    return {
        "figure3": {
            "periods": 50,
            "seeds": [1, 2, 3, 4, 5],
            "rms_by_population": errors,
            "example_paths": paths,
            "tail_slope": slope,
            "published_slope": -0.51,
        },
        "figure4": {"noise_variance": variance.tolist(), "stationary_r": fixed},
        "figure5": {
            "r0": 0.1,
            "persistence_assumed_from_4_1": 0.99,
            "variance_assumed_from_4_1": 1.0,
            "analytic_paths": trajectories,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2) + "\n", encoding="utf8")
