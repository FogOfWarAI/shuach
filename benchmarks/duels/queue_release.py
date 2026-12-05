"""Compare two queue-release policies on identical synthetic arrival streams."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import sem, t

from gamematch.matching.queue import simulate_duel_queue

SEEDS = range(8100, 8164)
ENTRANTS = 400
RATES = (0.15, 1.0)
BASE_GAP = 50
WIDE_GAP = 150
WIDEN_AFTER = 12
PATIENCE = 30
METRICS = ("entrant_match_fraction", "served_wait_p90_seconds", "served_mean_rating_gap")


def generate_stream(seed, rate):
    rng = np.random.default_rng(seed)
    arrivals = np.floor(rng.exponential(1 / rate, ENTRANTS).cumsum()).astype(int)
    ratings = rng.normal(1500, 200, ENTRANTS)
    return [(i, int(time), float(ratings[i])) for i, time in enumerate(arrivals)]


def measure(entrants, widened_gap):
    matches, expired = simulate_duel_queue(
        entrants,
        base_gap=BASE_GAP,
        widened_gap=widened_gap,
        widen_after=WIDEN_AFTER,
        max_wait=PATIENCE,
    )
    served = [player for a, b, _ in matches for player in (a, b)]
    departed = served + [player for player, _ in expired]
    if len(departed) != len(entrants) or set(departed) != {player for player, _, _ in entrants}:
        raise ValueError("Each entrant must be matched or expire exactly once")
    arrivals = {player: arrive for player, arrive, _ in entrants}
    ratings = {player: rating for player, _, rating in entrants}
    waits = [time - arrivals[player] for a, b, time in matches for player in (a, b)]
    if min(waits) < 0 or max(waits) > PATIENCE:
        raise ValueError("Service time falls outside an entrant's waiting window")
    if any(time - arrivals[player] != PATIENCE for player, time in expired):
        raise ValueError("Unserved entrant failed to reach the declared deadline")
    gaps = [abs(ratings[a] - ratings[b]) for a, b, _ in matches]
    return [len(served) / len(entrants), np.percentile(waits, 90), np.mean(gaps)]


def compare(rate):
    scores = {"fixed": [], "widening": []}
    for seed in SEEDS:
        entrants = generate_stream(seed, rate)
        for policy, gap in (("fixed", BASE_GAP), ("widening", WIDE_GAP)):
            scores[policy].append(measure(entrants, gap))
    paired = np.array(scores["widening"]) - np.array(scores["fixed"])
    center = paired.mean(axis=0)
    radius = sem(paired, axis=0) * t.ppf(0.975, len(SEEDS) - 1)
    return {
        "policy_means_across_worlds": {
            p: dict(zip(METRICS, np.mean(values, axis=0))) for p, values in scores.items()
        },
        "matched_entrants_across_worlds": {
            p: round(sum(row[0] for row in values) * ENTRANTS) for p, values in scores.items()
        },
        "widening_minus_fixed_paired_worlds": {
            key: {
                "estimate": center[i],
                "paired_t_95": [center[i] - radius[i], center[i] + radius[i]],
            }
            for i, key in enumerate(METRICS)
        },
    }


def simulate():
    return {
        "design": {
            "world_seeds_inclusive": [SEEDS.start, SEEDS.stop - 1],
            "independent_worlds_per_condition": len(SEEDS),
            "entrants_per_world": ENTRANTS,
            "total_entrants_per_policy_per_condition": ENTRANTS * len(SEEDS),
            "arrivals": "Poisson; arrival times floored to seconds",
            "rating_distribution": "Normal(1500, 200^2)",
            "base_gap_points": BASE_GAP,
            "widened_gap_points": WIDE_GAP,
            "widen_after_seconds": WIDEN_AFTER,
            "expire_after_seconds": PATIENCE,
        },
        "worlds_by_arrivals_per_second": {str(rate): compare(rate) for rate in RATES},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(simulate(), indent=2) + "\n", encoding="utf-8", newline="\n")
