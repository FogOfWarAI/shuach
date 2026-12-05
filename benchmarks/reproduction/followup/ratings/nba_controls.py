"""Evaluate MOVDA's three additional published baselines on the same dated NBA release."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import trueskill
from scipy.special import expit, ndtr


def main(path, source):
    spec = importlib.util.spec_from_file_location("reference_glicko2", source)
    glicko = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(glicko)
    df = pd.read_csv(path)
    df = df[
        df.season_id.astype(str).str.startswith("2") & df.game_date.str[:4].between("2013", "2023")
    ].dropna(subset=["pts_home", "pts_away"])
    df = df.sort_values(["game_date", "game_id"])
    games = list(
        df[["team_id_home", "team_id_away", "pts_home", "pts_away"]].itertuples(
            index=False, name=None
        )
    )
    train = int(0.7 * len(games))
    test = int(0.9 * len(games))
    results = {}

    def add(label, params, probs):
        truth = np.asarray([g[2] > g[3] for g in games])
        p = np.asarray(probs)
        val = np.mean((p[train:test] - truth[train:test]) ** 2)
        if label not in results or val < results[label]["validation_brier"]:
            results[label] = {
                "parameters": params,
                "validation_brier": val,
                "test_brier": np.mean((p[test:] - truth[test:]) ** 2),
                "test_accuracy": np.mean((p[test:] > 0.5) == truth[test:]),
            }

    for k in [8, 16, 24, 32]:
        for multiplier in [0.05, 0.1, 0.2]:
            for cap in [2, 3]:
                ratings = {}
                probs = []
                for a, b, x, y in games:
                    left, right = ratings.get(a, 1500), ratings.get(b, 1500)
                    p = expit(np.log(10) / 400 * (left - right))
                    probs.append(p)
                    change = k * max(1, min(cap, multiplier * abs(x - y))) * ((x > y) - p)
                    ratings[a], ratings[b] = left + change, right - change
                add("linear_mov", dict(k=k, multiplier=multiplier, cap=cap), probs)
    for tau in [0.3, 0.5, 1.0]:
        env = glicko.Glicko2(tau=tau)
        ratings = {}
        probs = []
        for a, b, x, y in games:
            left, right = [ratings.get(i, env.create_rating()) for i in (a, b)]
            sl, sr = map(env.scale_down, (left, right))
            probs.append(env.expect_score(sl, sr, env.reduce_impact(sr)))
            if x > y:
                ratings[a], ratings[b] = env.rate_1vs1(left, right)
            else:
                ratings[b], ratings[a] = env.rate_1vs1(right, left)
        add("glicko2", {"tau": tau}, probs)
    for beta in [25 / 8, 25 / 6, 25 / 4]:
        env = trueskill.TrueSkill(beta=beta, draw_probability=0)
        ratings = {}
        probs = []
        for a, b, x, y in games:
            left, right = [ratings.get(i, env.create_rating()) for i in (a, b)]
            probs.append(
                ndtr((left.mu - right.mu) / np.sqrt(left.sigma**2 + right.sigma**2 + 2 * beta**2))
            )
            if x > y:
                ratings[a], ratings[b] = env.rate_1vs1(left, right)
            else:
                ratings[b], ratings[a] = env.rate_1vs1(right, left)
        add("trueskill", {"beta": beta}, probs)
    return {
        "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "glicko_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "train": train,
        "validation": test - train,
        "test": len(games) - test,
        "results": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("games", type=Path)
    p.add_argument("glicko2", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.write_text(json.dumps(main(a.games, a.glicko2), indent=2) + "\n", encoding="utf8")
