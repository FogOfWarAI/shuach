# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 GameMatch contributors

"""Forecast the classified field of held-out Grand Prix races from previous placings."""

import argparse
import hashlib
import json
import zipfile
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from gamematch.models.ffa_glicko2 import FFAGlicko2
from gamematch.models.placements import PlacementRating, RaceElo

SOURCE = "https://github.com/f1db/f1db/releases/download/v2024.9.0/f1db-csv.zip"
SHA256 = "e3f265904e5455d92678fe848df61e4afeedecedc186766b4367b7611159f6fc"


def evaluate(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("expected F1DB release v2024.9.0")
    with zipfile.ZipFile(path) as archive:
        races = pd.read_csv(archive.open("f1db-races.csv"), usecols=["id", "year", "date"])
        results = pd.read_csv(
            archive.open("f1db-races-race-results.csv"),
            usecols=["raceId", "driverId", "positionNumber", "points"],
        )
    fixtures = []
    for race in races[races.year.between(2010, 2023)].sort_values("date").itertuples():
        field = results[(results.raceId == race.id) & results.positionNumber.notna()]
        if field.driverId.duplicated().any():
            raise ValueError("ambiguous result for a participant")
        places = dict(zip(field.driverId, field.positionNumber))
        scores = dict(zip(field.driverId, field.points.fillna(0.0)))
        fixtures.append(
            (race.year, int(pd.Timestamp(race.date, tz="UTC").timestamp()), places, scores)
        )
    train_count = sum(year < 2022 for year, _, _, _ in fixtures)
    report = {}
    for method in (
        "mmr",
        "mmr-fast",
        "mmx",
        "mmr-simple",
        "glicko",
        "bar",
        "trueskill",
        "cfsys",
        "tcsys",
        "speed",
        "endure",
        "strict",
        "casual",
        "pairs",
        "gaps",
    ):
        if method in {"speed", "endure"}:
            model = RaceElo(method)
        elif method in {"strict", "casual", "pairs", "gaps"}:
            model = FFAGlicko2(method)
        else:
            model = PlacementRating(method)
        correct = comparisons = 0
        race_accuracy = []
        winner_credit = []
        for year, date, places, points in fixtures:
            if year < 2022:
                if method == "gaps":
                    model.update(places, date, scores=points)
                else:
                    model.update(places, date)
                continue
            skill = dict(zip(places, model.skills(places)))
            first = min(places, key=places.get)
            predicted_first = [p for p in skill if skill[p] == max(skill.values())]
            winner_credit.append((first in predicted_first) / len(predicted_first))
            scores = []
            for a, b in combinations(places, 2):
                if places[a] == places[b]:
                    continue
                ordering = (skill[a] - skill[b]) * (places[b] - places[a])
                scores.append(1 if ordering > 0 else 0.5 if ordering == 0 else 0)
            correct += sum(scores)
            comparisons += len(scores)
            race_accuracy.append(float(np.mean(scores)))
        report[method] = {
            "pairwise_accuracy": correct / comparisons,
            "race_mean_accuracy": float(np.mean(race_accuracy)),
            "winner_accuracy_by_rating": float(np.mean(winner_credit)),
        }
    return {
        "source": SOURCE,
        "sha256": SHA256,
        "train_races": train_count,
        "test_races": len(fixtures) - train_count,
        "test_classified_pairs": comparisons,
        "metrics": report,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(evaluate(args.archive), indent=2) + "\n", encoding="utf-8", newline="\n"
    )
