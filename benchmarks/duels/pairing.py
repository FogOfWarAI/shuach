"""Compare fixed-pool 1v1 pairing policies under the same simulated arrivals."""

import argparse
import json
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import sem, t

from gamematch.matching.duels import pair_duels

PLAYERS, ACTIVE, WARMUP, ROUNDS = 96, 48, 12, 60
SEEDS = range(7000, 7064)
POLICIES = ("random", "rating_adjacent", "recent_target")
METRICS = ("mean_abs_true_win_probability_minus_half", "four_result_streak_rate")


def world(seed, rating_noise_sd):
    rng = np.random.default_rng(seed)
    ability = rng.normal(1500.0, 200.0, PLAYERS)
    estimated = ability + rating_noise_sd * rng.standard_normal(PLAYERS)
    true_p = expit((ability[:, None] - ability[None, :]) * np.log(10) / 400)
    histories = {k: defaultdict(lambda: deque(maxlen=4)) for k in POLICIES}
    totals = {k: np.zeros(3) for k in POLICIES}
    for round_id in range(WARMUP + ROUNDS):
        active = rng.choice(PLAYERS, ACTIVE, replace=False).tolist()
        ratings = {player: estimated[player] for player in active}
        # Fix a potential outcome for every unordered pair before any policy acts.
        uniforms = rng.random((PLAYERS, PLAYERS))
        for policy in POLICIES:
            history = histories[policy]
            if round_id < WARMUP or policy == "random":
                pairs = zip(active[::2], active[1::2])
            else:
                window = 4 if policy == "recent_target" else 0
                pairs = pair_duels(ratings, history, window=window)
            for pair in pairs:
                left, right = sorted(pair)
                p_win = true_p[left, right]
                left_won = int(uniforms[left, right] < p_win)
                history[left].append(left_won)
                history[right].append(1 - left_won)
                if round_id >= WARMUP:
                    totals[policy][0] += abs(p_win - 0.5)
                    for player in (left, right):
                        last = history[player]
                        if len(last) == 4:
                            totals[policy][1] += sum(last) in (0, 4)
                            totals[policy][2] += 1
    matches = ROUNDS * ACTIVE // 2
    return {k: [total[0] / matches, total[1] / total[2]] for k, total in totals.items()}


def simulate():
    results = {
        "design": {
            "seeds": [SEEDS.start, SEEDS.stop - 1],
            "independent_worlds": len(SEEDS),
            "players": PLAYERS,
            "active_per_round": ACTIVE,
            "common_random_warmup_rounds": WARMUP,
            "scored_rounds": ROUNDS,
            "matches_per_world_and_policy": ROUNDS * ACTIVE // 2,
            "true_ability_sd": 200,
            "logistic_scale": 400,
            "target_history_games": 4,
        },
        "scenarios": {},
    }
    for sd in (0, 150):
        worlds = [world(seed, sd) for seed in SEEDS]
        scores = {key: np.array([w[key] for w in worlds]) for key in POLICIES}
        paired = scores["recent_target"] - scores["rating_adjacent"]
        center = paired.mean(axis=0)
        radius = sem(paired, axis=0) * t.ppf(0.975, len(worlds) - 1)
        results["scenarios"][str(sd)] = {
            "policy_means": {k: dict(zip(METRICS, s.mean(axis=0))) for k, s in scores.items()},
            "recent_minus_adjacent_paired_worlds": {
                key: {
                    "estimate": float(center[i]),
                    "paired_t_95": [float(center[i] - radius[i]), float(center[i] + radius[i])],
                }
                for i, key in enumerate(METRICS)
            },
        }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(simulate(), indent=2) + "\n", encoding="utf-8", newline="\n")
