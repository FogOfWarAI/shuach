"""TrueSkill under normal and lognormal hidden skill, following Christiansen et al."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import trueskill
from scipy.special import ndtr

SPLITS = np.array([[0, *other] for other in combinations(range(1, 12), 5)])


def simulate(seed, distribution, *, population=1200, rounds=201):
    if population < 12 or population % 12:
        raise ValueError("population must fill 6v6 matches")
    rng = np.random.default_rng(seed)
    sigma = 25/3
    beta = sigma/2
    environment = trueskill.TrueSkill(mu=25., sigma=sigma, beta=beta, tau=sigma/100,
                                      draw_probability=0.)
    if distribution == "normal":
        true = rng.normal(25., sigma, population)
    else:
        logvar = np.log1p((sigma/25.)**2)
        true = rng.lognormal(np.log(25.)-logvar/2, np.sqrt(logvar), population)
    ratings = [environment.create_rating() for _ in true]
    curves, rejected = {}, 0
    for turn in range(1, rounds+1):
        # Independent twelve-player pools; at most one game per account per round.
        pending = rng.permutation(population)
        while len(pending):
            retry = []
            for pool in pending.reshape(-1, 12):
                mu = np.array([ratings[i].mu for i in pool])
                margins = 2*mu[SPLITS].sum(1)-mu.sum()
                best = np.abs(margins).argmin()
                variance = 12*beta**2 + sum(ratings[i].sigma**2 for i in pool)
                if ndtr(abs(margins[best])/np.sqrt(variance)) > .55:
                    retry.extend(pool)
                    rejected += 1
                    continue
                mask = np.zeros(12, dtype=bool)
                mask[SPLITS[best]] = True
                a, b = pool[mask], pool[~mask]
                chance = ndtr((true[a].sum()-true[b].sum())/(np.sqrt(12)*beta))
                rank = (0, 1) if rng.random() < chance else (1, 0)
                updated = environment.rate(([ratings[i] for i in a], [ratings[i] for i in b]),
                                           ranks=rank)
                for team, new in zip((a, b), updated):
                    for p, rating in zip(team, new):
                        ratings[p] = rating
            # An unbalanced final pool cannot change its best split on a retry.
            # Allow it to remain idle until fresh opponents arrive in the next round.
            if len(retry) < 24:
                break
            pending = rng.permutation(retry)
        if turn in (1, 10, 50, 100, rounds):
            curves[str(turn)] = np.corrcoef(true, [r.mu for r in ratings])[0, 1]
    return {"population": population, "rounds": rounds, "rejected_pools": rejected,
            "rating_skill_correlation": curves}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    results = {f"{name}_{seed}": simulate(seed, name) for seed in (17, 31)
               for name in ("normal", "lognormal")}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")
