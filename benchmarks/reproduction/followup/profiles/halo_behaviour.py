"""Rebuild the HaloFit Slayer and CTF arms of behavioral player rating (#95)."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from pubg_rank import select_games
from pubg_ratings import replay
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from team_games import acc

CSV_SHA = "bee2b2890a58b1aec517d752f046a1ed6384c8d10097aae302b7e7b3222ac307"
SOURCE = "https://web.archive.org/web/20160611005932id_/http://halofit.org/datasets/complete.zip"


def evaluate(d, mode):
    d = d[(d.ext_source == "bungie") & (d.game_type == mode)].copy()
    # The external game ID has a repeated sentinel. The dated series game resolves it.
    d["game"] = d.groupby(
        ["date_played", "ext_game_id", "series_name", "game_in_series"], dropna=False
    ).ngroup()
    valid = d.groupby("game").agg(
        players=("player_name", "nunique"),
        rows=("player_name", "size"),
        teams=("team_color", "nunique"),
        won=("this_team_won", "sum"),
    )
    g = valid.index[
        (valid.players == 8) & (valid.rows == 8) & (valid.teams == 2) & (valid.won == 4)
    ]
    d = (
        d[d.game.isin(g)]
        .sort_values(["date_played", "game", "team_color", "player_name"])
        .reset_index(drop=True)
    )
    assert (d.groupby(["game", "team_color"]).size() == 4).all()
    assert (d.groupby(["game", "team_color"]).this_team_won.nunique() == 1).all()
    d["experience"] = 1
    fields = [
        "experience",
        "kills",
        "deaths",
        "this_team_won",
        "typestat1",
        "typestat2",
        "headshots",
        "melee",
        "grenades",
        "assists",
        "suicides",
        "betrayals",
    ]
    if mode == "Slayer":
        d["typestat2"] = pd.to_timedelta(d.typestat2).dt.total_seconds()
    d[fields] = d[fields].apply(pd.to_numeric, errors="raise")
    sums = d.groupby(["player_name", "date_played"])[fields].sum()
    hist = sums.groupby(level=0).cumsum() - sums
    v = (
        d[["player_name", "date_played"]]
        .join(hist, on=["player_name", "date_played"])[fields]
        .to_numpy()
    )
    n = np.maximum(v[:, 0], 1)
    vals = {
        "experience": v[:, 0],
        "kd": v[:, 1] / np.maximum(v[:, 2], 1),
        "win_rate": v[:, 3] / n,
        "spree_or_steal": v[:, 4] / n,
        "survival_or_stops": v[:, 5] / n,
        "accuracy": v[:, 6] / n,
        "melee": v[:, 7] / n,
        "grenades": v[:, 8] / n,
        "assist": v[:, 9] / n,
        "suicide": v[:, 10] / n,
        "betrayal": v[:, 11] / n,
    }
    x = pd.DataFrame(vals)
    p, pids = pd.factorize(d.player_name, sort=True)
    win = d.this_team_won.to_numpy()[::8]
    places = 2 - d.this_team_won.to_numpy()[::4]
    starts = np.arange(0, len(places) + 1, 2)
    ratings = {}
    for j, name in enumerate(("elo", "glicko", "trueskill")):
        raw, final = replay(p, places, starts, 1, j, 4, 0.833)
        a, b = raw.reshape(-1, 2).T
        ratings[name] = a - b
    groups = select_games(p.reshape(-1, 4), starts, np.bincount(p), final, 50)
    weights = {
        "Slayer": (
            [
                "kd",
                "spree_or_steal",
                "survival_or_stops",
                "win_rate",
                "grenades",
                "accuracy",
                "melee",
            ],
            [0.200283, 0.188712, 0.178849, 0.171211, 0.099063, 0.082214, 0.079668],
            ["experience", "assist", "betrayal", "suicide"],
            [0.330654, 0.320160, 0.249425, -0.065018, -0.034743],
        ),
        "Ctf": (
            ["kd", "accuracy", "win_rate", "grenades", "assist"],
            [0.293236, 0.234795, 0.192326, 0.142356, 0.137287],
            ["spree_or_steal", "experience", "betrayal", "melee", "suicide"],
            [0.330904, 0.249424, 0.219003, -0.076678, 0.073562, -0.050429],
        ),
    }
    factors, load, extra, omega = weights[mode]
    bounds = np.linspace(0, len(win), 7, dtype=int)
    pred = {
        k: np.full(len(win), np.nan) for k in ["equal_normalized", "table_ii", "refit_pca_logit"]
    }
    folds = []
    for a, b in zip(bounds[1:-1], bounds[2:]):
        norm = StandardScaler().fit(x.iloc[: a * 8])
        z = pd.DataFrame(norm.transform(x.iloc[: b * 8]), columns=x.columns)
        # The first PC has no nontrivial oblique rotation in a one-factor model.
        base = z[factors].to_numpy()
        _, basis = np.linalg.eigh(np.cov(base[: a * 8], rowvar=False))
        coeff = basis[:, -1] * np.sign(basis[0, -1])
        coeff /= abs(coeff).sum()
        other = z[extra].to_numpy()
        trained = np.c_[base @ coeff, other]
        model = LogisticRegression().fit(trained[: a * 8], d.this_team_won.iloc[: a * 8])
        scores = {
            "table_ii": np.c_[base @ load, other] @ omega,
            "refit_pca_logit": model.decision_function(trained),
            "equal_normalized": z.drop(columns=["betrayal", "suicide"]).sum(1).to_numpy()
            - z.betrayal
            - z.suicide,
        }
        for k, s in scores.items():
            high = np.asarray(s)[a * 8 : b * 8].reshape(-1, 2, 4).max(2)
            pred[k][a:b] = high[:, 0] - high[:, 1]
        folds.append(
            {
                "train": int(a),
                "test": int(b - a),
                "factor_columns": factors,
                "pca_loadings": coeff.tolist(),
                "logistic_coefficients": model.coef_[0].tolist(),
            }
        )
    scored = {}
    for group, ix in groups.items():
        common = ix[ix >= bounds[1]]
        scored[group] = {
            "all_ratings": {k: acc(s[ix], win[ix]) for k, s in ratings.items()},
            "same_forward_test": {
                k: acc(s[common], win[common]) for k, s in {**ratings, **pred}.items()
            },
        }
    return {"matches": len(win), "players": len(pids), "folds": folds, "results": scored}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with zipfile.ZipFile(args.archive) as z:
        if hashlib.sha256(z.read("complete.csv")).hexdigest() != CSV_SHA:
            raise ValueError("unexpected HaloFit file")
        with z.open("complete.csv") as f:
            df = pd.read_csv(f, low_memory=False)
    result = {
        "source": SOURCE,
        "csv_sha256": CSV_SHA,
        "archive_player_rows": len(df),
        "modes": {mode: evaluate(df, mode) for mode in ("Slayer", "Ctf")},
        "interpretation": "Bungie-recorded online scrims have complete statistics. CTF typestat1 is flag grabs, used for steals; Slayer typestat2 is average time alive. Source tournament matches lack the same telemetry. Forward folds and tie-half accuracy are explicit reconstruction choices.",
    }
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n"
    )
