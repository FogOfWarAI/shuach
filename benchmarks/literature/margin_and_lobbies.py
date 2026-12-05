"""MOVDA on NBA scores and Cinder on identical simulated candidate pools."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

from gamematch.matching.cinder import Cinder
from gamematch.models.movda import MOVDA

DIGEST = "d46ed3540ee8d9eca31b3e94cc8c777e0be5156173d814ebf65b8195e8d616bc"


def nba(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("expected original FiveThirtyEight nbaallelo.csv")
    df = pd.read_csv(path)
    games = df[(df.lg_id == "NBA") & (df._iscopy == 0) & (df.year_id >= 1990)]
    games = games.sort_values("gameorder")
    baseline = MOVDA(weight=0)
    differences, home, margins = [], [], []
    for g in games[games.year_id < 2005].itertuples():
        differences.append(baseline.difference(g.fran_id, g.opp_fran))
        home.append({"H": 1, "A": -1, "N": 0}[g.game_location])
        margins.append(g.pts - g.opp_pts)
        baseline.update(g.fran_id, g.opp_fran, int(g.pts > g.opp_pts), margins[-1])
    actual = []
    result = {}
    for weight in (0., .5, 1., 2.):
        model = MOVDA(weight=weight).fit_margin(differences, home, margins)
        model.ratings = baseline.ratings.copy()
        p, y = [], []
        for g in games[games.year_id >= 2005].itertuples():
            outcome = int(g.pts > g.opp_pts)
            if g.year_id >= 2011:
                p.append(model.probability(g.fran_id, g.opp_fran))
                y.append(outcome)
            model.update(g.fran_id, g.opp_fran, outcome, g.pts - g.opp_pts,
                         {"H": 1, "A": -1, "N": 0}[g.game_location])
        actual = y
        result[str(weight)] = {"brier": brier_score_loss(y, p), "log_loss": log_loss(y, p)}
    return {"nba_sha256": DIGEST, "fit_seasons": "1990-2004", "warmup_seasons": "2005-2010",
            "test_seasons": "2011-2015", "fit_games": len(margins), "test_games": len(actual),
            "fitted_alpha_beta_gamma_delta": model.parameters.tolist(), "by_lambda": result}


def lobbies():
    rng = np.random.default_rng(20261205)
    matcher = Cinder(0, 3000, 30, min_width=30)
    results = {}
    worlds = []
    for _ in range(400):
        means = rng.normal(1500, 250, (17, 1))
        ranks = np.clip(means+rng.normal(0, 180, (17, 5)), 0, 3000)
        profiles = [matcher.profile(values) for values in ranks]
        worlds.append((ranks, profiles))
    for threshold in (0., .25, .5, .75):
        distances, candidates = [], 0
        for ranks, profiles in worlds:
            options = []
            for j in range(1, 17):
                _, cost = matcher.compare(profiles[0], profiles[j], threshold)
                if cost is not None:
                    options.append((cost, j))
            candidates += len(options)
            if options:
                _, j = min(options)
                distances.append(float(np.abs(np.sort(ranks[0])-np.sort(ranks[j])).mean()))
        results[str(threshold)] = {"served_queries": len(distances),
                                   "surviving_candidates": candidates,
                                   "mean_served_wasserstein_elo": float(np.mean(distances))}
    return {"seed": 20261205, "queries": 400, "opponents_per_query": 16,
            "players_per_side": 5, "by_overlap_threshold": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nba_csv", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps({"movda": nba(args.nba_csv), "cinder": lobbies()},
                                      indent=2) + "\n", encoding="utf-8", newline="\n")
