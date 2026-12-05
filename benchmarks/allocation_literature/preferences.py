"""Seeded numerical checks for latency, profiles, queue composition and filtering."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from gamematch.matching.engagement_flow import optimize_streak_matching
from gamematch.matching.mean_field import optimal_filter
from gamematch.matching.preferences import (
    latency_groups,
    nested_round,
    preference_profile,
    style_teams,
)
from gamematch.matching.queue_rules import flexible_duels, party_queue
from gamematch.matching.surrogate import teams_by_roles
from gamematch.matching.team_policies import order_align


def group_latency(rng):
    cases = []
    for _ in range(128):
        location = rng.uniform(0, 100, size=(12, 2))
        distance = cdist(location, location, metric="cityblock")
        eligible = rng.random((12, 3)) < .65
        eligible[np.arange(12), rng.integers(3, size=12)] = True
        labels = {"random": np.array([rng.choice(np.flatnonzero(row)) for row in eligible])}
        for method in ("minmax", "boundary_first", "exact"):
            labels[method] = latency_groups(distance, eligible, method=method)
        cases.append({name: distance[x[:, None] == x].max() for name, x in labels.items()})
    return {name: np.mean([v[name] for v in cases]) for name in cases[0]}


def preferences(rng):
    rounds, skill_only, no_match = [], [], 0
    weights = np.array([.10, .10, .15, .30, .25, .10])
    assigned, shuffled = [], []
    recovered, constant = [], []
    for _ in range(256):
        skills = rng.uniform(0, 1, 32)
        platform = rng.integers(2, size=32)
        free = rng.integers(0, 5, size=32)
        history = rng.binomial(1, .5, (32, 6))
        skill = rng.uniform()
        choice = nested_round(0, skill, platform, free, skills, history, weights, band=.15)
        if choice is None:
            no_match += 1
        else:
            valid = np.flatnonzero((platform == 0) & (free > 0) & (np.abs(skills-skill) <= .15))
            rounds.append(history[choice] @ weights)
            skill_only.append(history[valid[np.abs(skills[valid]-skill).argmin()]] @ weights)
        utility = rng.uniform(size=(10, 5))
        allowed = rng.uniform(size=utility.shape) < .45
        allowed[np.arange(10), np.arange(10) % 5] = True
        allocation = teams_by_roles(utility, allowed)
        assigned.append(utility[np.arange(10), allocation[:, 1]].mean())
        shuffled.append(utility[np.arange(10), np.arange(10) % 5].mean())
        # Participant-specific linear preferences are hidden from Pearson estimation.
        profiles = rng.normal(size=(100, 6))
        hidden = rng.normal(size=6)
        ratings = profiles @ hidden + rng.normal(size=100)
        fitted = preference_profile(profiles[:70], ratings[:70])
        predicted = profiles[70:] @ fitted
        recovered.append(np.corrcoef(predicted, ratings[70:])[0, 1])
        constant.append(np.corrcoef(profiles[70:].mean(1), ratings[70:])[0, 1])
    return {"worlds": 256, "nested_rounds_served": len(rounds), "no_eligible_round": no_match,
            "mean_nested_fit": np.mean(rounds), "mean_nearest_skill_fit": np.mean(skill_only),
            "mean_role_utility": np.mean(assigned), "mean_prespecified_feasible_roles": np.mean(shuffled),
            "heldout_correlation_personal_profile": np.mean(recovered),
            "heldout_correlation_equal_weight_profile": np.mean(constant)}


def queues(rng):
    timestamps = np.cumsum(rng.exponential(1., size=100000))
    sizes = 1 + (rng.random(len(timestamps)) < .4).astype(int)
    results = {}
    for name in ("fifo", "lifo", "separate"):
        games, pending = party_queue(zip(timestamps, sizes), rule=name)
        waits = [stamp-timestamps[i] for stamp, a, b in games for i in a+b for _ in range(sizes[i])]
        results[name] = {"served_players": len(waits), "pending_tickets": len(pending),
                         "mean_served_wait": np.mean(waits), "variance_served_wait": np.var(waits),
                         "stationary_mean": (5 if name == "separate" else 3)/(2*(.6+2*.4))}
    for mode in ("side", "zone"):
        u = rng.uniform(size=10000)
        for flexible in (0., .2):
            p = np.where(u < .45, "A", np.where(u < 1-flexible, "B", "*"))
            pairs, pending = flexible_duels(p, mode=mode)
            wait = sum(j-i for i, j in pairs) + sum(len(p)-1-i for i in pending)
            results[f"{mode}_{flexible}"] = {"end_censored_mean_wait_periods": wait/len(p),
                                              "unserved": len(pending)}
    return results


def filtering(rng):
    # Pair partner rating coordinates with assortativity eta. Conditional residual
    # skills are independent N(0,1-r^2). Update and drift one player of each pair.
    r, beta, persistence = .6, .8, .95
    k, scale, analytic = optimal_filter(r, persistence, beta)
    a, b, e, f, noise, drift = rng.standard_normal((6, 250000))
    rows = []
    skill = r*a + np.sqrt(1-r*r)*e
    future = persistence*skill + np.sqrt(1-persistence**2)*drift
    for eta in (0., .5, .9):
        other = eta*a + np.sqrt(1-eta**2)*b
        other_skill = r*other + np.sqrt(1-r*r)*f
        observation = skill-other_skill+beta*noise
        after = scale*a + k*(observation-scale*(a-other))
        rows.append({"eta": eta, "simulated_correlation": np.corrcoef(after, future)[0, 1],
                     "analytic_correlation": analytic})
    return rows


def order_test(rng):
    wins, reference, shuffled = [], [], []
    for _ in range(512):
        a, b = rng.integers(100, size=(2, 32))
        i = order_align(a, b)
        objective = (a[:, None] > b).astype(int)
        exact = linear_sum_assignment(objective, maximize=True)
        wins.append(int((a[i] > b).sum()))
        reference.append(int(objective[exact].sum()))
        shuffled.append(int((a > b).sum()))
    return {"pools": len(wins), "agreed_with_optimum": int((np.array(wins) == reference).sum()),
            "mean_wins": np.mean(wins), "mean_index_order_wins": np.mean(shuffled)}


def streak_plans():
    results = []
    for low_share in (.25, .5, .75):
        arrivals = np.tile([low_share, 1-low_share], (30, 1))
        row = {"low_skill_arrival_fraction": low_share}
        for name, restriction in (("unrestricted", False), ("within_skill", True)):
            plan = optimize_streak_matching(arrivals, [[.5, .1], [.9, .5]], same_skill=restriction)
            row[name] = {"total_appearances": plan["active_mass"].sum(),
                         "terminal_active_mass": plan["active_mass"][-1]}
        results.append(row)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rng = np.random.default_rng(779)
    scores, teams = style_teams([[8,10,6,6], [4,8,8,10], [8,10,4,8],
                                [6,2,10,8], [2,4,8,6], [2,10,6,4]],
                               [20,2,0,3,12,2], [1]*6)
    results = {"seed": 779, "latency_128_worlds": group_latency(rng), "preferences": preferences(rng),
               "queues": queues(rng), "gaussian_filter": filtering(rng), "order_align": order_test(rng),
               "streak_plans": streak_plans(), "escape_room_table_replay": {
                   "scores": scores.tolist(), "teams": teams.tolist(),
                   "team_totals": scores[teams].sum(1).tolist()}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")
