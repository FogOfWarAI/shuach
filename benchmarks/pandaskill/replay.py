"""Chronological LoL skill benchmark on PandaScore's released professional matches."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from gamematch.models.batch_ratings import hypernode_skills
from gamematch.models.pandaskill import FEATURES, PandaSkillRating, RolePerformance
from gamematch.models.ratings import OpenSkillRating, TeamElo, TrueSkillRating

DIGESTS = {
    "raw/game_metadata.csv": "e05b8b9a1f3f5b28b271da8937febcfa627ea116fefa9b0ea496e1100c1a8caa",
    "raw/game_players_stats.csv": "fa33ab1d7ccf2ac9ca0eb9006773c1a5be1bf9193ae3cc6e7a59ace70d66c753",
    "preprocessing/game_features.csv": "1667277b4fce6bd48c0be2843cba680b61a7c95c486781fe5f60da8b052101b1",
}


def read(directory):
    frames = []
    for name, digest in DIGESTS.items():
        path = directory / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"unexpected checksum for {name}")
        frames.append(pd.read_csv(path))
    dates, stats, features = frames
    rows = stats.merge(features, on=["game_id", "player_id"], validate="one_to_one")
    rows = rows.merge(dates[["game_id", "date"]], on="game_id", validate="many_to_one")
    rows = rows.replace([np.inf, -np.inf], np.nan).dropna(
        subset=[*FEATURES, "win", "team_id", "role", "region", "region_change", "date"]
    )
    teams = rows.groupby(["game_id", "team_id"]).agg(
        size=("player_id", "size"),
        roles=("role", "nunique"),
        labels=("win", "nunique"),
        won=("win", "first"),
    )
    valid = teams.eval("size == 5 and roles == 5 and labels == 1")
    valid_teams = teams[valid].groupby(level=0).won.agg(["size", "sum"])
    valid_games = valid_teams.index[(valid_teams["size"] == 2) & (valid_teams["sum"] == 1)]
    rows = rows[rows.game_id.isin(valid_games)]
    return rows.sort_values(["date", "game_id", "team_id", "player_id"]).reset_index(drop=True)


def evaluate(directory, trees):
    data = read(directory)
    training = data[data.date < "2022"]
    warm = data[(data.date >= "2022") & (data.date < "2023")].copy()
    # One calendar day between last ratings update and first validation game.
    valid = data[(data.date >= "2023-01-02") & (data.date < "2024")]
    test = data[data.date >= "2024-01-02"]
    performance = RolePerformance().fit(training, trees=trees)
    warm["score"] = performance.scores(warm)
    panda = PandaSkillRating()
    models = {"elo": TeamElo(), "trueskill": TrueSkillRating(), "openskill": OpenSkillRating()}
    fixtures = []

    def rosters(game):
        ids = game.player_id.to_list()
        return ids[:5], ids[5:]

    for _, g in warm.groupby("game_id", sort=False):
        sides = rosters(g)
        y = int(g.win.iloc[0])
        for model in models.values():
            model.update(sides, 2 * y)
        panda.update(
            g.player_id.to_list(), g.region.to_list(), g.score.to_numpy(), g.region_change.to_list()
        )
        fixtures.append((*sides, 2 * y - 1))
    hz = hypernode_skills(fixtures)

    def design(rows):
        columns, labels = [], []
        for _, g in rows.groupby("game_id", sort=False):
            sides = rosters(g)
            # Birth regions may be inferred retrospectively in the source. For a
            # frozen forecast use only region last observed in rating training.
            personal = [panda.score(p, known_region.get(p)) for side in sides for p in side]
            elo = [[models["elo"].ratings.get(p, 0.0) for p in side] for side in sides]
            values = {name: model.features(sides) for name, model in models.items()}
            for name, agg in (("min", min), ("max", max), ("sum", sum)):
                values["elo_aggregate_" + name] = agg(elo[0]) - agg(elo[1])
            values["hypernode_h_zgl"] = sum(hz.get(p, 0) for p in sides[0]) - sum(
                hz.get(p, 0) for p in sides[1]
            )
            values["pandaskill"] = np.mean(personal[:5]) - np.mean(personal[5:])
            columns.append(values)
            labels.append(int(g.win.iloc[0]))
        return pd.DataFrame(columns), labels

    known_region = warm.drop_duplicates("player_id", keep="last").set_index("player_id").region
    xval, yval = design(valid)
    xtest, ytest = design(test)
    result = {}
    probabilities = {"constant": np.full(len(ytest), np.mean(yval))}
    for name in xval:
        calibration = make_pipeline(StandardScaler(), LogisticRegression(C=1))
        calibration.fit(xval[[name]], yval)
        probabilities[name] = calibration.predict_proba(xtest[[name]])[:, 1]
    for name, p in probabilities.items():
        result[name] = {
            "accuracy": accuracy_score(ytest, p >= 0.5),
            "log_loss": log_loss(ytest, p),
            "auc": roc_auc_score(ytest, p),
        }
    return {
        "data_sha256": DIGESTS,
        "trees_per_role": trees,
        "games": {
            k: v.game_id.nunique()
            for k, v in (
                ("performance_fit", training),
                ("ratings_fit", warm),
                ("calibration", valid),
                ("test", test),
            )
        },
        "metrics": result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--trees", type=int, default=2000)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(evaluate(args.data, args.trees), indent=2) + "\n", encoding="utf-8", newline="\n"
    )
