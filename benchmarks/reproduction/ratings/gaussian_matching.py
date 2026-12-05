"""Monte Carlo check of the signal-matched Gaussian rating accuracy transition."""

import argparse
import json
from pathlib import Path

import numpy as np

from gamematch.matching.mean_field import optimal_filter


def evaluate(players):
    rows = []
    for initial in (0.4, 0.8):
        noise, persistence = 0.7, 0.98
        gain, scale, reference = optimal_filter(initial, persistence, noise)
        rng = np.random.default_rng(20261206)
        z, other, e1, e2, zgame, znext = rng.normal(size=(6, players))
        u = np.sqrt(1 - initial**2)
        skill = initial * z + u * e1
        future = persistence * skill + np.sqrt(1 - persistence**2) * znext
        for rho in (0, 0.5, 0.95):
            opponent_rating = rho * z + np.sqrt(1 - rho**2) * other
            opponent_skill = initial * opponent_rating + u * e2
            observed = skill - opponent_skill + noise * zgame
            innovation = observed - scale * (z - opponent_rating)
            estimates = {}
            for label, k in (("no_update", 0), ("optimal", gain), ("double_gain", 2 * gain)):
                estimates[label] = float(np.corrcoef(future, scale * z + k * innovation)[0, 1])
            rows.append(
                {
                    "r": initial,
                    "matched_rating_correlation": rho,
                    "noise_sd": noise,
                    "persistence": persistence,
                    "optimal_gain": gain,
                    "predicted_next_r": reference,
                    "empirical_next_r": estimates,
                }
            )
    return {
        "source": "https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5603240",
        "reference_model": "https://arxiv.org/abs/2512.22038",
        "simulated_players": players,
        "seed": 20261206,
        "runs": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--players", type=int, default=100000)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(json.dumps(evaluate(args.players), indent=2) + "\n", encoding="utf-8")
