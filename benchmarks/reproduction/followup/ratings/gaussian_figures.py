"""Nozawa Figures 2–5: finite populations, equilibrium accuracy, and controlled matching."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq


def transition(r, scale, eta, gain, beta2, lam):
    d = r - scale
    u = 1 - r * r
    cov = r * (scale + gain * d * (1 - eta)) + gain * u
    var = (
        scale**2
        + 2 * scale * gain * d * (1 - eta)
        + gain**2 * (2 * d * d * (1 - eta) + 2 * u + beta2)
    )
    return lam * cov / np.sqrt(var)


def finite(n, seed, tmax):
    rng = np.random.default_rng(seed)

    def unit(x):
        return (x - x.mean()) / x.std()

    skill = unit(rng.normal(size=n))
    raw = unit(rng.normal(size=n))
    rating = unit(raw - (raw @ skill / n) * skill)
    r = 0.0
    err = []
    for _ in range(tmax):
        order = rng.permutation(n).reshape(-1, 2)
        a, b = order.T
        surprise = skill[a] - skill[b] + rng.normal(size=n // 2) - (rating[a] - rating[b])
        rating[a] += 0.1 * surprise
        rating[b] -= 0.1 * surprise
        skill = 0.99 * skill + np.sqrt(1 - 0.99**2) * rng.normal(size=n)
        rating = unit(rating)
        r = transition(r, 1, 0, 0.1, 1, 0.99)
        err.append((np.corrcoef(skill, rating)[0, 1] - r) ** 2)
    return float(np.sqrt(np.mean(err)))


def optimum(r, beta2, lam):
    if r == 0:
        return lam * np.sqrt(1 / (2 + beta2))
    u = 1 - r * r
    return transition(r, r, 0, u / (2 * u + beta2), beta2, lam)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    sizes = [10, 100, 1000, 10000, 100000]
    reps = 8
    rows = [
        {"players": n, "rms_errors": [finite(n, 20261206 + i, 50) for i in range(reps)]}
        for n in sizes
    ]
    slope = np.polyfit(np.log(sizes[2:]), np.log([np.mean(r["rms_errors"]) for r in rows[2:]]), 1)[
        0
    ]
    stationary = [
        {
            "persistence": lam,
            "equilibria": [
                {
                    "noise_variance": b,
                    "r": 1.0 if lam == 1 else brentq(lambda r: optimum(r, b, lam) - r, 0, 1),
                }
                for b in [0.001, 0.1, 0.5, 1, 2, 3, 4, 5]
            ],
        }
        for lam in [1, 0.995, 0.99, 0.95]
    ]
    paths = []
    for eta in (0, 0.5, 0.9):
        for adaptive in (False, True):
            r = 0.1
            trace = []
            for _ in range(15):
                scale = r if adaptive else 1
                u = 1 - r * r
                # Same optimal signal-matched gain for the fixed-scale ablation.
                r = transition(r, scale, eta, u / (2 * u + 1), 1, 0.99)
                trace.append(r)
            paths.append({"eta": eta, "adaptive_scale": adaptive, "trace": trace})
    welfare = []
    for r in [0.2, 0.5, 0.8]:
        kappa = 0.1
        closed = max(0, 1 - np.sqrt(kappa) / r)
        grid = np.linspace(0, 0.9999, 10000)
        best = grid[np.argmax(grid * r * r - kappa * grid / (1 - grid))]
        welfare.append(dict(r=r, closed_optimum=closed, grid_optimum=best))
    a.output.write_text(
        json.dumps(
            {
                "figure2_kappa_assumed": 0.1,
                "figure2": welfare,
                "figure3": rows,
                "rounds": 50,
                "replicates": reps,
                "figure3_asymptotic_slope": slope,
                "published_slope": -0.51,
                "figure4": stationary,
                "figure5_assumed": {"persistence": 0.99, "beta2": 1},
                "figure5": paths,
            },
            indent=2,
        )
        + "\n"
    )
