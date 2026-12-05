"""Cold-start simulation using the validated NBA controls and a final-200-game reference."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gamematch.models.movda import MOVDA

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("games", type=Path)
    p.add_argument("parameters", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    previous = json.loads(a.parameters.read_text())
    if hashlib.sha256(a.games.read_bytes()).hexdigest() != previous["snapshot_sha256"]:
        raise ValueError("parameters were fit with a different release")
    df = pd.read_csv(a.games)
    df = df[
        df.season_id.astype(str).str.startswith("2") & df.game_date.str[:4].between("2013", "2023")
    ].dropna(subset=["pts_home", "pts_away"])
    df = df.sort_values(["game_date", "game_id"])
    games = list(
        df[["team_id_home", "team_id_away", "pts_home", "pts_away"]].itertuples(
            index=False, name=None
        )
    )
    n = previous["train"] + previous["validation"]
    test = games[n:]
    teams = sorted({t for left, right, _, _ in test for t in (left, right)})
    out = {}
    for name, params in previous["evaluated"].items():
        model = MOVDA(k=params["k"], weight=params["lambda"])
        model.parameters = np.array(params["fitted_parameters"])
        for left, right, x, y in games[:n]:
            model.update(left, right, float(x > y), x - y, home=1)
        trained = model.ratings.copy()
        rows = []
        for team in teams:
            model.ratings = trained.copy()
            model.ratings[team] = 0.0
            trajectory = []
            appearances = []
            for left, right, x, y in test:
                model.update(left, right, float(x > y), x - y, home=1)
                trajectory.append(model.ratings[team])
                appearances.append(team in (left, right))
            trajectory = np.array(trajectory)
            target = np.mean(trajectory[-200:])
            outside = np.flatnonzero(np.abs(trajectory - target) > 20)
            first = int(outside[-1] + 1) if outside.size else 0
            rows.append(
                {
                    "team": team,
                    "censored": first >= len(test),
                    "league_games": first + 1 if first < len(test) else None,
                    "appearances": sum(appearances[: first + 1]) if first < len(test) else None,
                }
            )
        vals = [v["league_games"] for v in rows if not v["censored"]]
        out[name] = {
            "teams": rows,
            "converged": len(vals),
            "mean_league_games_among_converged": np.mean(vals) if vals else None,
            "median_league_games_among_converged": np.median(vals) if vals else None,
        }
    a.output.write_text(
        json.dumps(
            {
                "data_sha256": previous["snapshot_sha256"],
                "test": len(test),
                "teams": len(teams),
                "band": 20,
                "reference": "mean post-game rating in final 200 league games",
                "results": out,
            },
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )
