# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 GameMatch contributors

"""Known-skill experiments for adaptive duels and luck-adjusted hand score updates."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import spearmanr

from gamematch.matching.active_elo import MaxInElo
from gamematch.models.hand_scores import HandScoreRating


def evaluate():
    bandit, hands = [], []
    for seed in range(32):
        rng = np.random.default_rng(seed)
        strength = rng.permutation(np.linspace(-1.3, 1.3, 10))
        noise = rng.random((400, 10, 10))
        stats = {}
        for adaptive in (True, False):
            model = MaxInElo(10, batch=40, gamma=3, seed=seed)
            selector = np.random.default_rng(seed)
            regret = 0.0
            for t in range(400):
                pair = model.pair() if adaptive else selector.choice(10, 2, replace=False)
                if pair is None:
                    # Commit to the sole surviving arm for the remaining rounds.
                    regret += (400 - t) * (max(strength) - strength[model.average.argmax()])
                    break
                a, b = sorted(pair)
                y = noise[t, a, b] < expit(strength[a] - strength[b])
                regret += max(strength) - (strength[a] + strength[b]) / 2
                model.observe(a, b, int(y))
            stats["maxin" if adaptive else "random"] = {
                "correct_top": bool(model.average.argmax() == strength.argmax()),
                "cumulative_regret": float(regret),
                "comparisons": model.rounds,
            }
        bandit.append(stats)
        # Generate final residual points directly; this is not a Rummy engine.
        model = HandScoreRating(beta=0.01269)
        no_hand = HandScoreRating(beta=0)
        for _ in range(1000):
            a, b = rng.choice(10, size=2, replace=False)
            h1, h2 = rng.integers(0, 81, size=2)
            p = expit((strength[b] - strength[a]) + np.log(10) * 0.01269 * (h1 - h2))
            total = int(rng.integers(1, 81))
            left = rng.binomial(total, p)
            for rating in (model, no_hand):
                rating.update(a, b, h1, h2, left, total - left)
        hands.append(
            {
                k: float(spearmanr(strength, [r.ratings[i] for i in range(10)]).statistic)
                for k, r in (("with_hand", model), ("omit_hand", no_hand))
            }
        )
    return {
        "seeds": 32,
        "arms": 10,
        "duel_budget": 400,
        "hand_games_per_world": 1000,
        "bandit_mean": {
            m: {k: float(np.mean([r[m][k] for r in bandit])) for k in bandit[0][m]}
            for m in bandit[0]
        },
        "hand_mean_spearman": {k: float(np.mean([r[k] for r in hands])) for k in hands[0]},
        "bandit_worlds": bandit,
        "hand_worlds": hands,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(evaluate(), indent=2) + "\n", encoding="utf-8", newline="\n")
