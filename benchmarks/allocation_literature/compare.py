"""Seeded held-out multi-match allocation experiment with an enumerable optimum."""

import argparse
import json
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from gamematch.matching.pool_models import AssignmentGraph, PoolPolicy, TeamComparison
from gamematch.matching.surrogate import assign_roles, recover_teams


def schedules():
    """One representative per pair of unordered, side-symmetric 2v2 matches."""
    def splits(four):
        for teammate in four[1:]:
            left = (four[0], teammate)
            yield left + tuple(p for p in four if p not in left)

    pool = range(8)
    for rest in combinations(range(1, 8), 3):
        first = (0, *rest)
        second = tuple(i for i in pool if i not in first)
        for a in splits(first):
            for b in splits(second):
                yield a + b


ORDERS = torch.tensor(list(schedules()))
MATCHES = torch.unique(ORDERS.reshape(-1, 4), dim=0)
# Unique matchups can repeat across whole-pool schedules.
MATCH_INDEX = {tuple(row): idx for idx, row in enumerate(MATCHES.tolist())}
ROWS = torch.tensor([[MATCH_INDEX[tuple(a)], MATCH_INDEX[tuple(b)]]
                     for a, b in ORDERS.reshape(-1, 2, 4).tolist()])


def draw_pools(rng, count):
    x = torch.tensor(rng.normal(size=(count, 8, 3)), dtype=torch.float32)
    return x.gather(1, x[:, :, :1].argsort(dim=1).expand_as(x))


def advantage(players):
    teams = players.unflatten(-2, (2, 2))
    strength = teams[..., 0].mean(-1) + 0.7 * teams[..., 1].prod(-1) + 0.2 * teams[..., 2].sum(-1)
    return ((strength[..., 0] - strength[..., 1]) / 2).tanh()


def costs(pools, order):
    ordered = pools.gather(1, order[:, :, None].expand_as(pools)).reshape(-1, 2, 4, 3)
    return advantage(ordered).abs().mean(1)


def fit_models(train, seed):
    torch.manual_seed(seed)
    # The training oracle and relative margins use the declared synthetic mechanism.
    all_cost = advantage(train[:, MATCHES]).abs()[:, ROWS].mean(-1)
    chosen = ORDERS[all_cost.argmin(1)]
    team_ids = torch.arange(4).repeat_interleave(2).expand_as(chosen)
    labels = torch.zeros_like(chosen).scatter(1, chosen, team_ids)
    graph = AssignmentGraph(3, 4)
    scorer = TeamComparison([1, 1, 1])
    opt = torch.optim.Adam([*graph.parameters(), *scorer.parameters()], lr=.003)
    for _ in range(220):
        index = torch.randint(len(train), (48,))
        x = train[index]
        allowed = torch.ones(len(x), 8, 4, dtype=torch.bool)
        target = labels[index]
        logits = graph(x, allowed)
        game = x[torch.arange(len(x))[:, None], MATCHES[torch.randint(len(MATCHES), (len(x),))]]
        fitted = scorer(list(game.unflatten(1, (2, 2)).split(1, -1)))
        loss = F.cross_entropy(logits.transpose(1, 2), target) + F.mse_loss(fitted, advantage(game))
        opt.zero_grad()
        loss.backward()
        opt.step()

    policies = []
    for graph_mode in (False, True):
        actor = PoolPolicy(3, 2, graph=graph_mode)
        opt = torch.optim.Adam(actor.parameters(), lr=.002)
        for _ in range(150):
            x = train[torch.randint(len(train), (48,))]
            with torch.no_grad():
                order, old_logp = actor(x)
                reward = -costs(x, order)
                adv = (reward - reward.mean()) / reward.std().clamp_min(1e-6)
            for _ in range(2):
                _, logp = actor(x, order=order)
                ratio = (logp - old_logp).exp()
                a = adv[:, None]
                objective = torch.minimum(ratio * a, ratio.clamp(.8, 1.2) * a).mean()
                opt.zero_grad()
                (-objective).backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.)
                opt.step()
        policies.append(actor)
    return graph, scorer, policies


def repair_within_match(order, predicted):
    # Destroy the two side assignments, keeping the four selected players, and
    # repair by choosing the cheapest of the three possible unordered splits.
    result = []
    for match in order.reshape(2, 4).tolist():
        p, q, r, s = sorted(match)
        choices = ((p, q, r, s), (p, r, q, s), (p, s, q, r))
        result.extend(min(choices, key=lambda row: predicted[MATCH_INDEX[row]]))
    return result


def evaluate(seed):
    rng = np.random.default_rng(seed)
    train = draw_pools(rng, 512)
    test = draw_pools(rng, 128)
    graph, scorer, (global_policy, engagement_policy) = fit_models(train, seed)
    with torch.inference_mode():
        true = advantage(test[:, MATCHES]).abs()[:, ROWS].mean(-1)
        oracle = true.min(1).values
        p = graph(test, torch.ones(len(test), 8, 4, dtype=torch.bool)).softmax(-1).numpy()
        mg = torch.from_numpy(np.stack([recover_teams(row, [2]*4).argsort(kind="stable") for row in p]))
        game = test[:, MATCHES].reshape(-1, 2, 2, 3)
        estimate = scorer(list(game.split(1, -1))).reshape(len(test), -1).abs()
        optmatch = [repair_within_match(torch.arange(8), row) for row in estimate]
        glo = global_policy(test, greedy=True)[0]
        en = engagement_policy(test, greedy=True)[0]
        repaired = [repair_within_match(row, quality) for row, quality in zip(en, estimate)]
        candidates = {"random": torch.from_numpy(np.stack([rng.permutation(8) for _ in test])),
                      "tier_order": torch.arange(8).expand(len(test), -1),
                      "mgmatch_surrogate": mg, "optmatch_tier_planner": torch.tensor(optmatch),
                      "glomatch_pool_policy": glo, "enmatch_decoder_only": en,
                      "enmatch_with_repair": torch.tensor(repaired),
                      "exhaustive_learned_scorer": ORDERS[estimate[:, ROWS].mean(-1).argmin(1)],
                      "oracle": ORDERS[true.argmin(1)]}
        results = {}
        for key, order in candidates.items():
            if not (order.sort(dim=1).values == torch.arange(8)).all():
                raise ValueError(f"infeasible schedule from {key}")
            error = costs(test, order)
            regret = error - oracle
            results[key] = {"mean_absolute_advantage": error.mean().item(),
                            "mean_regret": regret.mean().item(),
                            "optimal_schedules": (regret.abs() < 1e-6).sum().item()}
        return results


def role_check(seed):
    rng = np.random.default_rng(seed)
    roles = np.array(list(permutations(range(5))))
    gains, optimal = [], 0
    for _ in range(128):
        u = rng.uniform(size=(5, 5))
        mask = rng.uniform(size=u.shape) > .4
        mask[np.arange(5), np.arange(5)] = True
        allocation = assign_roles(u, mask)
        scores = u[np.arange(5), roles].sum(1)
        best = scores[mask[np.arange(5), roles].all(1)].max()
        assigned = u[np.arange(5), allocation].sum()
        optimal += int(np.isclose(assigned, best))
        gains.append(assigned - np.trace(u))
    return {"pools": 128, "verified_optimal": optimal, "mean_utility_gain_over_identity": np.mean(gains)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    seeds = (123, 456, 789)
    results = {"training_pools_per_seed": 512, "test_pools_per_seed": 128,
               "distinct_feasible_schedules_per_pool": len(ORDERS),
               "role_assignment": role_check(84),
               "seeds": {str(seed): evaluate(seed) for seed in seeds}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")
