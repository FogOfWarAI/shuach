"""Replay the six released Indian Rummy strategies with score and hand-aware Elo."""

import argparse
import hashlib
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

from gamematch.models.hand_scores import HandScoreRating


def strategy_names():
    import rummy

    return {
        a.__name__: a
        for a in [
            rummy.DefeatHeur,
            rummy.RandomAgent,
            rummy.MinscoreAgent,
            rummy.MindistAgent,
            rummy.MindistscoreAgent,
            rummy.MindistOpp2Agent,
        ]
    }


def play(fixture):
    import rummy

    a, b, seed = fixture
    agents = strategy_names()
    game = rummy.RummyGame(
        [agents[a](name=a), agents[b](name=b)],
        ndeck=1,
        njoker=1,
        handsize=13,
        seed=seed,
        log=False,
        maxround=50,
    )
    initial = []
    draw = game.deck.draw

    def capture(n):
        cards = draw(n)
        if n == 13 and len(initial) < 2:
            initial.append(list(cards))
        return cards

    with patch.object(game.deck, "draw", capture):
        result = game.playgame()
    hand = [rummy.mscore(h, game.wcj, game.rules, maxscore=80) for h in initial]
    scores = [result["sc1"], result["sc2"]]
    if not all(np.isfinite(scores)) or len(hand) != 2:
        raise RuntimeError("invalid gym output")
    return {"a": a, "b": b, "seed": seed, "initial_min_scores": hand, "final_scores": scores}


def evaluate(checkout, repetitions, workers):
    sys.path.insert(0, str(checkout.resolve()))
    names = list(strategy_names())
    custom = HandScoreRating(beta=-0.01269)
    elo = {name: 1000.0 for name in names}
    stats = {name: [] for name in names}
    pairings = list(itertools.permutations(names, 2))
    fixtures = []
    for repetition in range(repetitions):
        rng = np.random.default_rng(20261206 + repetition)
        for index in rng.permutation(len(pairings)):
            a, b = pairings[index]
            fixtures.append((a, b, 20261206 + repetition * len(pairings) + int(index)))

    if workers == 1:
        results = list(map(play, fixtures))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(play, fixtures))
    for fixture in results:
        a, b = fixture["a"], fixture["b"]
        hand = fixture["initial_min_scores"]
        scores = fixture["final_scores"]
        y = 0.5 if scores[0] == scores[1] else float(scores[0] < scores[1])
        delta = 32 * (y - 1 / (1 + 10 ** ((elo[b] - elo[a]) / 400)))
        elo[a] += delta
        elo[b] -= delta
        custom.update(a, b, *hand, *scores)
        stats[a].append(y)
        stats[b].append(1 - y)
    source = checkout / "rummy/game/game.py"
    return {
        "source": "https://github.com/purushottam-saha/Rummy",
        "gym_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "cycles": repetitions,
        "games": len(results),
        "published_games_per_ordered_pair": 4500,
        "benchmark_games_per_ordered_pair": repetitions,
        "gym_configuration": {
            "decks": 1,
            "printed_jokers": 1,
            "wildcard": True,
            "hand": 13,
            "maxround": 50,
        },
        "summary": {
            n: {"mean_score": np.mean(stats[n]), "elo": elo[n], "hand_rating": custom.ratings[n]}
            for n in names
        },
        "first_cycle": results[:30],
        "fixture_sha256": hashlib.sha256(json.dumps(results, sort_keys=True).encode()).hexdigest(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout", type=Path)
    p.add_argument("--repetitions", type=int, default=1)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(
        json.dumps(evaluate(args.checkout, args.repetitions, args.workers), indent=2) + "\n",
        encoding="utf-8",
    )
