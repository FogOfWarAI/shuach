"""Frozen-rating comparison on a fixed-clock cohort from the January 2013 Lichess archive."""

import argparse
import hashlib
import io
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import zstandard
from scipy.special import expit, logit

from gamematch.models.ratings import GlickoDuel, TeamElo

ARCHIVE = "lichess_db_standard_rated_2013-01.pgn.zst"
SHA256 = "aa40b3671fa3cf1072eb182892cd90b0e1e003a4a5943492f64b77e7f3fd1635"
RESULTS = {"0-1": 0, "1/2-1/2": 1, "1-0": 2}


@dataclass(frozen=True)
class Game:
    stamp: str
    site: str
    teams: tuple
    outcome: int


def headers(stream):
    game = {}
    for line in stream:
        if line.startswith("["):
            key, value = line.rstrip()[1:-1].split(" ", 1)
            game[key] = value[1:-1]
        elif game and not line.strip():
            yield game
            game = {}
    if game:
        yield game


def load(path, clock):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256:
        raise ValueError(f"Expected the official January 2013 archive; got {digest}")
    counts = Counter()
    games, sites = [], set()
    with (
        path.open("rb") as file,
        io.TextIOWrapper(
            zstandard.ZstdDecompressor().stream_reader(file), encoding="utf-8"
        ) as stream,
    ):
        for row in headers(stream):
            counts["archive_games"] += 1
            if row["TimeControl"] != clock:
                continue
            counts["clock_matches"] += 1
            if not row["UTCDate"].startswith("2013.01."):
                counts["outside_month"] += 1
                continue
            white, black = row["White"].casefold(), row["Black"].casefold()
            if {white, black} & {"", "-", "?", "anonymous"} or white == black:
                counts["unknown_or_repeated_identity"] += 1
                continue
            if row["Result"] not in RESULTS:
                counts["unknown_outcome"] += 1
                continue
            site = row["Site"]
            if site in sites:
                raise ValueError(f"Duplicate game in evaluation cohort: {site}")
            sites.add(site)
            stamp = row["UTCDate"] + " " + row["UTCTime"]
            games.append(Game(stamp, site, ((white,), (black,)), RESULTS[row["Result"]]))
    return sorted(games, key=lambda x: (x.stamp, x.site)), counts


def metrics(y, probability):
    decisive = y != 0.5
    return {
        "mean_squared_score_error": float(np.mean((probability - y) ** 2)),
        "fractional_cross_entropy_nats": float(
            -np.mean(y * np.log(probability) + (1 - y) * np.log1p(-probability))
        ),
        "decisive_accuracy": float(np.mean((probability[decisive] >= 0.5) == y[decisive])),
    }


def day_interval(dates, paired_losses):
    """Resample whole UTC dates with replacement; ratio uses all resampled games."""
    blocks, day_ids = np.unique(dates, return_inverse=True)
    n = np.bincount(day_ids)
    loss = np.bincount(day_ids, weights=paired_losses)
    rng = np.random.default_rng(20261205)
    draws = rng.integers(len(blocks), size=(10000, len(blocks)))
    boot = loss[draws].sum(axis=1) / n[draws].sum(axis=1)
    return {
        "estimate": float(paired_losses.mean()),
        "utc_date_blocks": int(len(blocks)),
        "percentile_95": np.quantile(boot, [0.025, 0.975]).tolist(),
    }


def evaluate(path, clock):
    games, counts = load(path, clock)
    train = [g for g in games if g.stamp[:10] < "2013.01.21"]
    test = [g for g in games if g.stamp[:10] >= "2013.01.22"]
    counts.update(train=len(train), embargo=len(games) - len(train) - len(test), test=len(test))
    appearances = Counter(team[0] for g in train for team in g.teams)
    cold = np.array([any(not appearances[t[0]] for t in g.teams) for g in test])
    y = np.array([g.outcome / 2 for g in test])
    dates = np.array([g.stamp[:10] for g in test])
    prior = float(np.mean([g.outcome / 2 for g in train]))
    models = {"elo": TeamElo(), "glicko_1": GlickoDuel()}
    result = {
        "source": f"https://database.lichess.org/standard/{ARCHIVE}",
        "sha256": SHA256,
        "clock": clock,
        "split_utc": {"train": "2013-01-01/20", "embargo": "2013-01-21", "test": "2013-01-22/31"},
        "counts": dict(counts),
        "test_outcomes": {
            "white_wins": int(sum(y == 1)),
            "draws": int(sum(y == 0.5)),
            "black_wins": int(sum(y == 0)),
        },
        "test_games_with_unseen_player": int(sum(cold)),
        "train_white_mean_points": prior,
        "metrics": {"train_white_mean": metrics(y, np.full(y.shape, prior))},
        "subgroups": {},
        "no_color_correction": {},
    }
    losses = {}
    for name, model in models.items():
        for game in train:
            model.update(game.teams, game.outcome)
        scores = np.array([model.features(game.teams) for game in test])
        p = expit(scores + logit(prior))
        result["metrics"][name] = metrics(y, p)
        result["no_color_correction"][name] = metrics(y, expit(scores))
        result["subgroups"][name] = {
            "both_seen_in_train": metrics(y[~cold], p[~cold]),
            "any_unseen_in_train": metrics(y[cold], p[cold]),
        }
        losses[name] = (p - y) ** 2
    result["glicko_minus_elo_squared_score_error"] = day_interval(
        dates, losses["glicko_1"] - losses["elo"]
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--clock", choices=["300+0", "180+0"], default="300+0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(evaluate(args.archive, args.clock), indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
