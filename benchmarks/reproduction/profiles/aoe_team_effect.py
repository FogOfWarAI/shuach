"""Estimate the team-player effect on independent dated AoE2 random-map fixtures."""

import argparse
import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from gamematch.models.team_profiles import TeamPlayerEffect


def evaluate(directory):
    columns = [
        "matchId",
        "started",
        "finished",
        "leaderboard",
        "map",
        "profileId",
        "rating",
        "team",
        "won",
        "civ",
    ]
    hashes, frames = {}, []
    for date in pd.date_range("2025-12-01", "2026-01-12"):
        name = f"match-{date:%Y-%m-%d}.parquet"
        path = directory / name
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        frame = pd.read_parquet(path, columns=columns)
        league = "rm_1v1" if date < pd.Timestamp("2026-01-04") else "rm_team"
        frames.append(frame[frame.leaderboard.eq(league)])
    data = pd.concat(frames).drop_duplicates(["matchId", "profileId"])
    data = data.dropna(subset=["profileId", "team", "won", "map", "civ"]).sort_values(
        ["started", "matchId", "team", "profileId"]
    )
    # Omit cross-midnight games so a day's updates always precede the next day's predictions.
    data = data[data.started.dt.normalize() == data.finished.dt.normalize()].copy()
    data["day"] = (data.started.dt.normalize() - pd.Timestamp("2026-01-01", tz="UTC")).dt.days + 1
    solo = data[(data.day <= 3) & (data.leaderboard == "rm_1v1")].dropna(subset=["rating"])
    solo_elo = (
        solo.sort_values("finished")
        .drop_duplicates("profileId", keep="last")
        .set_index("profileId")
        .rating
    )
    default_elo = float(solo_elo.median())
    exp = Counter(zip(solo.profileId, solo["map"], solo.civ))
    team = data[(data.day >= 4) & (data.leaderboard == "rm_team")]
    size = team.groupby("matchId").profileId.transform("size")
    results = {
        f"{n}v{n}": team_results(team[size == 2 * n], n, solo_elo, default_elo, exp.copy())
        for n in (2, 3, 4)
    }
    return {
        "solo_reference_games": solo.matchId.nunique(),
        "solo_reference_players": len(solo_elo),
        "by_team_size": results,
        "input_sha256": hashes,
    }


def team_results(team, n, solo_elo, default_elo, exp):
    prior_pairs = Counter()
    features, rosters, wins, days, known, duration, team_values = [], [], [], [], [], [], []
    for day, block in team.groupby("day", sort=True):
        new_exp, new_pairs = Counter(), Counter()
        for _, match in block.groupby("matchId", sort=False):
            players = match.profileId.to_numpy(dtype=int).reshape(2, n)
            sides = match.team.to_numpy().reshape(2, n)
            outcomes = match.won.to_numpy(dtype=bool).reshape(2, n)
            if (
                sides[0, 0] == sides[1, 0]
                or not (sides == sides[:, :1]).all()
                or outcomes[0, 0] == outcomes[1, 0]
                or not (outcomes == outcomes[:, :1]).all()
            ):
                continue
            ids = [tuple(s) for s in players]
            keys = list(zip(match.profileId, match["map"], match.civ))
            pair_keys = [list(combinations(side, 2)) for side in ids]
            elo = [[solo_elo.get(p, default_elo) for p in side] for side in ids]
            exposure = np.log1p([exp[k] for k in keys]).reshape(2, n)
            familiarity = [
                np.mean(np.log1p([prior_pairs[k] for k in pairs])) for pairs in pair_keys
            ]
            team_values.append(
                np.column_stack((np.mean(elo, axis=1), exposure.mean(axis=1), familiarity))
            )
            duration.append((match.finished.iloc[0] - match.started.iloc[0]).total_seconds() / 60)
            features.append(
                [
                    np.mean(elo[0]) - np.mean(elo[1]),
                    exposure[0].mean() - exposure[1].mean(),
                    familiarity[0] - familiarity[1],
                ]
            )
            rosters.append(ids)
            wins.append(int(outcomes[0, 0]))
            days.append(day)
            known.append(sum(p in solo_elo for side in ids for p in side))
            new_exp.update(keys)
            for pairs in pair_keys:
                new_pairs.update(pairs)
        prior_pairs.update(new_pairs)
        exp.update(new_exp)
    x, y, days = np.asarray(features), np.asarray(wins), np.asarray(days)
    ref, train, test = days <= 7, (days >= 8) & (days <= 11), days == 12

    def fit(inputs, split):
        return make_pipeline(StandardScaler(), LogisticRegression()).fit(inputs[split], y[split])

    first_stage = fit(x[:, :2], ref)
    proficiency = first_stage.predict_proba(x[:, :2])[:, 1]
    tpe = TeamPlayerEffect().fit(
        [r for r, mask in zip(rosters, ref) if mask], proficiency[ref], y[ref]
    )
    effect = np.asarray([tpe.difference(r, min_games=10) for r in rosters])
    result = {}
    models = {}
    for name, design in {
        "solo_elo": x[:, :1],
        "task_proficiency": proficiency[:, None],
        "proficiency_and_familiarity": np.c_[proficiency, x[:, 2]],
        "with_tpe": np.c_[proficiency, x[:, 2], effect],
    }.items():
        models[name] = fit(design, train)
        p = models[name].predict_proba(design[test])[:, 1]
        imbalance = np.abs(p - 0.5)
        minutes = np.asarray(duration)[test]
        result[name] = {
            "accuracy": accuracy_score(y[test], p > 0.5),
            "log_loss": log_loss(y[test], p),
            "spearman_predicted_imbalance_vs_duration": spearmanr(imbalance, minutes).statistic,
            "lowest_imbalance_quartile_mean_minutes": minutes[
                imbalance <= np.quantile(imbalance, 0.25)
            ].mean(),
            "highest_imbalance_quartile_mean_minutes": minutes[
                imbalance >= np.quantile(imbalance, 0.75)
            ].mean(),
        }
        enough = np.asarray(known)[test] >= n
        result[name]["test_with_at_least_half_known_solo_ratings"] = {
            "games": int(enough.sum()),
            "log_loss": log_loss(y[test][enough], p[enough]),
        }
    ids = np.flatnonzero(test)
    tickets = [frozenset(side) for i in ids for side in rosters[i]]
    tpe_values = [[tpe.difference((side, []), min_games=10) for side in rosters[i]] for i in ids]
    values = np.dstack((np.asarray(team_values)[test], np.asarray(tpe_values))).reshape(-1, 4)
    queue = simulate_queue(values, tickets, first_stage, models)
    return {
        "reference_team_games": int(ref.sum()),
        "training_team_games": int(train.sum()),
        "test_team_games": int(test.sum()),
        "minimum_reference_team_appearances": 10,
        "test_fraction_with_known_solo_elo": np.mean(np.asarray(known)[test]) / (2 * n),
        "qualifying_tpe_players": sum(n >= 10 for n in tpe.counts.values()),
        "heldout_scores": result,
        "simulated_queue": queue,
    }


def simulate_queue(values, tickets, first_stage, models):
    """Counterfactual team arrivals, frozen predictions and a shared arrival order."""
    rng = np.random.default_rng(1581)
    arrivals = rng.permutation(len(values))[:2000]
    results = {}
    for policy in ("solo_elo", "with_tpe"):
        runs = []
        for cutoff in (0.05, 0.1, 0.2):
            waiting, waits, selected_gaps = [], [], []
            forced = 0
            for tick, new in enumerate(arrivals):
                waiting.append((tick, new))
                start, a = waiting[0]
                options = [
                    (k, t, b)
                    for k, (t, b) in enumerate(waiting[1:], 1)
                    if tickets[a].isdisjoint(tickets[b])
                ]
                if not options:
                    continue
                diffs = values[a] - values[[b for _, _, b in options]]
                proficiency = first_stage.predict_proba(diffs[:, :2])[:, 1]
                full_x = np.column_stack((proficiency, diffs[:, 2:]))
                full_gap = abs(models["with_tpe"].predict_proba(full_x)[:, 1] - 0.5)
                gaps = (
                    full_gap
                    if policy == "with_tpe"
                    else abs(models["solo_elo"].predict_proba(diffs[:, :1])[:, 1] - 0.5)
                )
                best = gaps.argmin()
                if gaps[best] > cutoff and tick - start < 20:
                    continue
                forced += int(gaps[best] > cutoff)
                k, other_start, _ = options[best]
                selected_gaps.append(full_gap[best])
                waits.extend((tick - start, tick - other_start))
                waiting.pop(k)
                waiting.pop(0)
            runs.append(
                {
                    "cutoff_abs_p_minus_half": cutoff,
                    "served_teams": len(waits),
                    "unserved_teams": len(waiting),
                    "mean_wait_arrival_ticks": np.mean(waits),
                    "forced_matches": forced,
                    "mean_predicted_gap_full_model": np.mean(selected_gaps),
                }
            )
        results[policy] = runs
    return {
        "team_arrivals": len(arrivals),
        "seed": 1581,
        "force_after_ticks": 20,
        "policies": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.write_text(
        json.dumps(evaluate(a.directory), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
