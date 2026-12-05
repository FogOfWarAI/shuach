"""Compare H1–H7 skill decompositions on public professional LoL post-draft fixtures."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from replay import DIGESTS
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

from gamematch.models.skill_decomposition import HYPOTHESES, SkillDecomposition


def evaluate(directory):
    names = ("raw/game_metadata.csv", "raw/game_players_stats.csv")
    for name in names:
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != DIGESTS[name]:
            raise ValueError(f"unexpected checksum for {name}")
    dates = pd.read_csv(directory / names[0], usecols=["game_id", "date"])
    columns = ["game_id", "team_id", "win", "player_id", "champion_name"]
    data = pd.read_csv(directory / names[1], usecols=columns).merge(dates, validate="many_to_one")
    data = data.dropna(subset=["team_id", "player_id", "champion_name", "win", "date"])
    data = data.sort_values(["date", "game_id", "team_id", "player_id"])
    rosters = {"train": [], "validate": [], "test": []}
    outcomes = {k: [] for k in rosters}
    for _, game in data.groupby("game_id", sort=False):
        teams = list(game.groupby("team_id", sort=True))
        if (
            len(teams) != 2
            or game.player_id.nunique() != 10
            or game.win.nunique() != 2
            or any(len(g) != 5 or g.win.nunique() != 1 for _, g in teams)
        ):
            continue
        day = game.date.iloc[0][:10]
        if day in ("2023-01-01", "2024-01-01"):
            continue
        split = "train" if day < "2023" else "validate" if day < "2024" else "test"
        rosters[split].append([list(zip(g.player_id, g.champion_name)) for _, g in teams])
        outcomes[split].append(int(teams[0][1].win.iloc[0]))
    metrics = {}
    for name in HYPOTHESES:
        best, best_loss = None, np.inf
        for c in (0.1, 1.0, 10.0):
            model = SkillDecomposition(name, c=c).fit(rosters["train"], outcomes["train"])
            loss = log_loss(outcomes["validate"], model.probabilities(rosters["validate"]))
            if loss < best_loss:
                best, best_loss = model, loss
        p = best.probabilities(rosters["test"])
        y = outcomes["test"]
        metrics[name] = {
            "features": len(best.vocab),
            "C": best.c,
            "validation_log_loss": best_loss,
            "test_accuracy": accuracy_score(y, p >= 0.5),
            "test_auc": roc_auc_score(y, p),
            "test_log_loss": log_loss(y, p),
        }
    return {
        "source_files": {f: DIGESTS[f] for f in names},
        "counts": {k: len(v) for k, v in outcomes.items()},
        "hypotheses": metrics,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(evaluate(args.data), indent=2) + "\n", encoding="utf-8", newline="\n"
    )
