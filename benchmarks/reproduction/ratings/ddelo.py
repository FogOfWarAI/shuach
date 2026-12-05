"""DD-Elo trajectory using the published move-level release and authors' program."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def evaluate(checkout, path, player):
    sys.path.insert(0, str(checkout))
    from src.ddm_elo import dd_elo

    df = pd.read_csv(path)
    games = df.loc[(df.move_ply == 0) | (df.move_ply < df.move_ply.shift())].reset_index(drop=True)
    actual = games.white_elo.where(games.white_player == player, games.black_elo).to_numpy(
        dtype=float
    )
    if not ((games.white_player == player) | (games.black_player == player)).all():
        raise ValueError("player missing from one or more games")
    # Starting estimate comes from the first recorded pre-game rating.
    predictions = dd_elo(path, player, float(actual[0]))
    rows = {}
    for label, column in [("elo", "cal_elo"), ("dd_elo", "delta_ddcps")]:
        trajectory = predictions[column].to_numpy()
        errors = trajectory[:-1] - actual
        rows[label] = {
            "mae_to_observed_pregame": float(np.mean(abs(errors))),
            "rmse_to_observed_pregame": float(np.mean(errors**2) ** 0.5),
            "final_after_last_game": float(trajectory[-1]),
        }
    return {
        "player": player,
        "input": "https://huggingface.co/datasets/tyzhou-cs/DD-Elo-Data",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "author_ddm_sha256": hashlib.sha256((checkout / "src/ddm_elo.py").read_bytes()).hexdigest(),
        "games": len(games),
        "plies": len(df),
        "initial_rating": float(actual[0]),
        "results": rows,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout", type=Path)
    p.add_argument("csv", type=Path)
    p.add_argument("--player", default="A95Taha")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(
        json.dumps(evaluate(args.checkout, args.csv, args.player), indent=2) + "\n",
        encoding="utf-8",
    )
