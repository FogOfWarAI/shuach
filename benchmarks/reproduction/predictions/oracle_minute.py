"""Kim et al.'s LoL calibration loss on pre-cutoff gold, experience, and lineups."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from gcn_author import DATA_SHA

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pandaskill"))
from minute_calibration import evaluate_design  # noqa: E402


def evaluate(source):
    if hashlib.sha256(source.read_bytes()).hexdigest() != DATA_SHA:
        raise ValueError("expected 2020-10-16 Oracle's Elixir")
    fields = ["gameid", "date", "side", "position", "champion", "result", "gamelength"]
    fields += [f"{stat}diffat{minute}" for stat in ("gold", "xp") for minute in (10, 15)]
    df = pd.read_csv(source, usecols=fields)
    players = df[df.position.ne("team")]
    champs = sorted(players.loc[players.date < "2020-06", "champion"].dropna().unique())
    champion_index = {champ: i for i, champ in enumerate(champs)}
    observations = [[], [], []]
    labels = [[], [], []]
    n_games = [0, 0, 0]
    for _, game in df.groupby("gameid", sort=True):
        blue = game[game.side.eq("Blue") & game.position.eq("team")]
        if len(blue) != 1:
            continue
        blue = blue.iloc[0]
        lineup = game[game.position.ne("team")]
        if list(lineup.groupby("side").size()) != [5, 5] or lineup.champion.isna().any():
            continue
        if blue.result not in (0, 1) or not isinstance(blue.date, str):
            continue
        fold = int(blue.date >= "2020-06") + int(blue.date >= "2020-08")
        composition = np.zeros(2 * len(champs))
        for player in lineup.itertuples(index=False):
            if player.champion in champion_index:
                composition[
                    int(player.side == "Red") * len(champs) + champion_index[player.champion]
                ] = 1
        eligible = False
        for minute in (10, 15):
            stats = np.array([minute, blue[f"golddiffat{minute}"], blue[f"xpdiffat{minute}"]])
            if blue.gamelength < minute * 60 or not np.isfinite(stats).all():
                continue
            eligible = True
            observations[fold].append(np.r_[stats, composition])
            labels[fold].append(int(blue.result))
        n_games[fold] += int(eligible)
    means = np.mean(observations[0], axis=0)
    scale = np.maximum(np.std(observations[0], axis=0), 0.05)
    splits = [
        (
            torch.tensor((np.asarray(features) - means) / scale, dtype=torch.float32),
            torch.tensor(y, dtype=torch.long),
        )
        for features, y in zip(observations, labels)
    ]
    return {
        "record": 146,
        "source": "Oracle's Elixir 2020-10-16",
        "source_sha256": DATA_SHA,
        "games_train_validation_test": n_games,
        "cutoffs": ["2020-06-01", "2020-08-01"],
        "minutes": [10, 15],
        "input_dimensions": len(means),
        "training_champions": len(champs),
        "paper": "https://ieee-cog.org/2020/papers/paper_221.pdf",
        "paper_ece": {"ce": 0.0447, "temperature_scaled_ce": 0.0111, "du_loss": 0.0057},
        "training": "Two hidden layers of 256, ReLU, Adam lr=0.0001, 20 epochs. 32 Gaussian training draws, 128 test draws. Ten equal-width confidence bins.",
        "difference": "Two timestamped snapshots per eligible pro fixture, rather than the authors' top 0.01% ladder cohort and full in-game snapshots. No contemporaneous kills in the release. Separate blue/red picks with unknown test-only champions omitted. Final kills and postgame gold/XP never enter features.",
        "results": evaluate_design(splits, hidden=256),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("oracle", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    args.output.write_text(json.dumps(evaluate(args.oracle), indent=2) + "\n", encoding="utf-8")
