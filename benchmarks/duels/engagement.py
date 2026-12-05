"""Fit and test next-day absence risk, then compare pairings on common replay pools."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from lichess import day_interval, load
from scipy.special import expit
from sklearn.metrics import brier_score_loss, log_loss

from gamematch.matching.eomm import pair_eomm
from gamematch.models.batch_ratings import whole_history
from gamematch.models.churn import OUTCOMES, OutcomeChurn


def evaluate(path):
    games, _ = load(path, "300+0")
    # A whole prior day has elapsed before any outcome enters the next day's history.
    daily = defaultdict(lambda: defaultdict(list))
    for g in games:
        day = int(g.stamp[8:10])
        for side, team in enumerate(g.teams):
            result = g.outcome if not side else 2 - g.outcome
            daily[day][team[0]].append(OUTCOMES[result])
    prior = defaultdict(list)
    train, test = [], []
    pools = {}
    for day in range(1, 31):
        pools[day] = {}
        for player, results in daily[day].items():
            past = tuple(prior[player][-2:])
            # First game on the day supplies one observed outcome per account-day.
            label = int(player not in daily[day+1])
            row = past, results[0], label
            if day <= 19:
                train.append(row)
            elif day >= 22:
                test.append((day, row))
            pools[day][player] = past
            prior[player].extend(results)
    churn = OutcomeChurn().fit(train)
    y = np.array([row[2] for _, row in test])
    risk = np.array([churn.risk(row[0], row[1]) for _, row in test])
    old_games = [g for g in games if int(g.stamp[8:10]) <= 20]
    rating = whole_history([(int(g.stamp[8:10]), g.teams[0][0], g.teams[1][0], g.outcome/2)
                            for g in old_games])
    draw = np.mean([g.outcome == 1 for g in old_games])

    def outcome(a, b):
        p = expit(rating.get(a, 0.) - rating.get(b, 0.))
        return (1-draw)*p, draw, (1-draw)*(1-p)

    rng = np.random.default_rng(20261205)
    totals = defaultdict(lambda: np.zeros(2))
    n = 0
    pool_count = 0
    leftover = 0
    for day in range(22, 31):
        histories = pools[day]
        ids = rng.permutation(sorted(histories)).tolist()
        leftover += len(ids) % 16

        def absence(player, result):
            return churn.risk(histories[player], result)

        for start in range(0, len(ids)-15, 16):
            pool = ids[start:start+16]
            ranked = sorted(pool, key=lambda p: rating.get(p, 0.))
            strategies = {"random": zip(pool[::2], pool[1::2]),
                          "skill_adjacent": zip(ranked[::2], ranked[1::2]),
                          "eomm": pair_eomm(pool, outcome, absence)}
            for name, pairs in strategies.items():
                for a, b in pairs:
                    probs = outcome(a, b)
                    cost = sum(p*(absence(a, s)+absence(b, t))/2
                               for p, s, t in zip(probs, reversed(OUTCOMES), OUTCOMES))
                    totals[name] += (cost, abs(probs[0]+0.5*draw-0.5))
            n += 8
            pool_count += 1
    return {"clock": "300+0", "endpoint": "no recorded same-clock game next UTC day",
            "train_account_days": len(train), "test_account_days": len(test),
            "test_absences": int(y.sum()), "training_risk": churn.prior,
            "test_log_loss": log_loss(y, risk), "test_brier": brier_score_loss(y, risk),
            "constant_brier": float(np.mean((y-churn.prior)**2)),
            "risk_minus_constant_brier": day_interval([day for day, _ in test],
                                                     (y-risk)**2 - (y-churn.prior)**2),
            "pools": pool_count, "pairs_per_policy": n, "leftover_accounts": leftover,
            "policy_estimates": {name: {"mean_predicted_absence": v[0]/n,
                                        "mean_abs_expected_points_gap": v[1]/n}
                                 for name, v in totals.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(evaluate(args.archive), indent=2) + "\n",
                           encoding="utf-8", newline="\n")
