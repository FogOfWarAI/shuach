"""Frozen public-data comparison of online, batch and through-time skill estimates."""

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
from lichess import day_interval, load, metrics
from scipy.special import expit, logit

from gamematch.models.batch_ratings import ThroughTime, hypernode_skills, whole_history
from gamematch.models.ratings import GlickoDuel, TeamElo
from gamematch.models.yuksel import YukselDuel


def evaluate(path, clock):
    games, counts = load(path, clock)
    train = [g for g in games if g.stamp[:10] < "2013.01.21"]
    test = [g for g in games if g.stamp[:10] >= "2013.01.22"]

    def fixture(g):
        day = date.fromisoformat(g.stamp[:10].replace(".", "-")).toordinal()
        return day, g.teams[0][0], g.teams[1][0], g.outcome / 2

    history = [fixture(g) for g in train]
    holdout = [fixture(g) for g in test]
    y = np.array([g.outcome / 2 for g in test])
    prior = logit(np.mean([row[-1] for row in history]))
    forecasts = {"constant": np.full(len(test), expit(prior))}
    for name, model in (("elo", TeamElo()), ("glicko", GlickoDuel()),
                        ("yuksel_incremental", YukselDuel(False)), ("yuksel_zero_sum", YukselDuel())):
        for g in train:
            model.update(g.teams, g.outcome)
        forecasts[name] = expit(np.array([model.features(g.teams) for g in test]) + prior)
    whr = whole_history(history)
    forecasts["whole_history"] = expit(np.array([whr.get(a, 0) - whr.get(b, 0)
                                                for _, a, b, _ in holdout]) + prior)
    hz = hypernode_skills((g.teams[0], g.teams[1], g.outcome - 1) for g in train)
    # The signed H-ZGL estimate is on a margin scale. Rescale [-1,1] to [0,1].
    raw = np.array([(1 + hz.get(a, 0) - hz.get(b, 0)) / 2 for _, a, b, _ in holdout])
    forecasts["hypernode_h_zgl"] = expit(logit(raw.clip(1e-6, 1 - 1e-6)) + prior)
    ttt = ThroughTime().fit(history)
    raw = np.array([ttt.expected_score(day, a, b) for day, a, b, _ in holdout])
    forecasts["trueskill_through_time"] = expit(logit(raw.clip(1e-10, 1-1e-10)) + prior)
    dates = [g.stamp[:10] for g in test]
    baseline = (forecasts["elo"] - y)**2
    return {"clock": clock, "archive_games": counts["archive_games"], "train": len(train),
            "embargo": len(games)-len(train)-len(test), "test": len(test),
            "metrics": {k: metrics(y, p) for k, p in forecasts.items()},
            "paired_mse_minus_elo": {k: day_interval(dates, (p-y)**2 - baseline)
                                     for k, p in forecasts.items() if k != "elo"}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    results = [evaluate(args.archive, clock) for clock in ("180+0", "300+0")]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")
