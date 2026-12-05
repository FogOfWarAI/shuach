"""Policy checks against stationary costs, exhaustive partitions and hidden preferences."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from gamematch.matching.active_pairs import learn_gaps, learn_ranking
from gamematch.matching.group_learning import group_learning
from gamematch.matching.team_policies import interval_partition, optimal_release, release_teams


def queues():
    rng = np.random.default_rng(19)
    rows = []
    for n in (1, 5):
        for q in (.1, .5):
            stream = rng.random(100000) < q
            for alpha in (.5, 3.):
                row = {"team_size": n, "high_probability": q, "imbalance_cost": alpha,
                       "selected_policy": optimal_release(n, q, alpha)}
                for name in ("greedy", "patient"):
                    run = release_teams(stream, n, name)
                    cost = (run["total_wait"] + 2*n*alpha*run["imbalanced_games"])/len(stream)
                    analytic = n if name == "patient" else n-.5+alpha*(1-(2*q-1)**(2*n))/2
                    row[name] = {"cost_per_arrival": cost, "stationary_theory": analytic,
                                 "unserved_at_horizon": len(run["unserved"])}
                rows.append(row)
    return rows


def active():
    truth = np.array([4., 1.9, 1.85, .02, 0., -2.])
    rows = []
    for seed in range(16):
        rng = np.random.default_rng(seed)

        def play(pairs):
            return [int(rng.random() < expit(truth[i]-truth[j])) for i, j in pairs]

        run = learn_gaps(range(6), play, epsilon=.16)
        wide = sum(abs(expit(truth[i]-truth[j]) - .5) > .16 for i, j in run["pairs"])
        rows.append({"seed": seed, "rounds": run["rounds"], "certified": run["certified"],
                     "wide_pairs": int(wide)})
    return rows


def unknown_ranks():
    truth = np.array([4., 3., 1., 0., -2., -3.])
    runs = []
    for seed in range(8):
        rng = np.random.default_rng(seed)

        def play(pairs):
            return [int(rng.random() < expit(truth[i]-truth[j])) for i, j in pairs]

        fitted = learn_ranking(rng.permutation(len(truth)), play, delta=.025)
        pairs = learn_gaps(fitted["ranking"], play, epsilon=.32, delta=.025)
        runs.append({"seed": seed, "ranking_correct": fitted["ranking"] == list(range(6)),
                     "ranking_rounds": fitted["rounds"], "gap_rounds": pairs["rounds"],
                     "certified": fitted["certified"] and pairs["certified"],
                     "wide_pairs": int(sum(abs(expit(truth[i]-truth[j])-.5) > .32
                                            for i, j in pairs["pairs"]))})
    return runs


def learning():
    rng = np.random.default_rng(31)
    gains = []
    for world in range(64):
        prefs = rng.dirichlet(np.ones(3), 12)
        x = rng.dirichlet(np.ones(3), size=(12, 24))

        def response(p, profile):
            engagement = np.exp(-3*np.linalg.norm(p - profile, axis=-1)**2)
            ability = .15 + .7*engagement
            return np.stack((ability, engagement), axis=-1)

        y = (response(prefs[:, None, :], x) + rng.normal(0, .04, (12, 24, 2))).clip(0, 1)
        histories = dict(enumerate(zip(x, y)))
        def score(k):
            result = group_learning(histories, (4, 4, 4), candidates=k, seed=world)
            states = [response(prefs[group], profile) for group, profile
                      in zip(result["groups"], result["profiles"])]
            return np.mean(states)
        gains.append(score(100) - score(1))
    return {"worlds": len(gains), "mean_paired_utility_gain": np.mean(gains),
            "standard_error": np.std(gains, ddof=1)/np.sqrt(len(gains))}


def partitions():
    from itertools import combinations

    # Independent brute force for the eight-player minimax reference.
    pool = tuple(range(8))
    schedules = []
    for rest in combinations(pool[1:], 3):
        one = (0, *rest)
        two = tuple(i for i in pool if i not in one)
        for a in one[1:]:
            for b in two[1:]:
                teams = []
                for group, member in ((one, a), (two, b)):
                    left = (group[0], member)
                    teams.append((left, tuple(i for i in group if i not in left)))
                schedules.append(teams)
    schedules = np.array(schedules)
    rng = np.random.default_rng(77)
    opt, approx = [], []
    for _ in range(128):
        skills = rng.uniform(0, 100, len(pool))

        def objective(indices):
            z = skills[np.asarray(indices)]
            gap = np.abs(z.sum(-1)[..., 0] - z.sum(-1)[..., 1])
            return (gap + z.std(axis=(-1, -2))).max(-1)

        opt.append(float(objective(schedules).min()))
        approx.append(float(objective(interval_partition(skills, 2))))
    return {"pools": len(opt), "mean_optimum": np.mean(opt), "mean_interval_policy": np.mean(approx),
            "observed_max_approximation_ratio": np.max(np.array(approx)/opt)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {"queue": queues(), "active_matching": active(), "unknown_ranks": unknown_ranks(),
              "group_learning": learning(),
              "offline_partition": partitions()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
