"""Hamilton's two-team TrueSkill and duel Elo on the same 90 splits as H-SVR."""

import argparse
import collections
import collections.abc
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ratings"))
from halo import games


def split(task):
    path, wheel, pct = task
    fixtures = [(a, b, int(np.sign(x - y))) for (a, x), (b, y) in games(path)]
    return evaluate_controls(fixtures, wheel, pct)


def evaluate_controls(fixtures, wheel, pct):
    if not hasattr(collections, "Sequence"):
        collections.Sequence = collections.abc.Sequence
    sys.path.insert(0, str(wheel.resolve()))
    from skills import DRAW, LOSE, WIN, Match, Team
    from skills.elo import EloCalculator
    from skills.trueskill import TrueSkillGameInfo, TwoTeamTrueSkillCalculator

    elo = EloCalculator(k_factor=32)
    ts = TwoTeamTrueSkillCalculator()
    info = TrueSkillGameInfo(initial_mean=25, stdev=8.33, beta=12.5, dynamics_factor=0.25)
    prior = info.default_rating()
    results = []
    for rep in range(10):
        ix = np.random.default_rng(20261206 + pct * 10 + rep).permutation(len(fixtures))
        cut = len(ix) * pct // 100
        er = {}
        tr = {}
        for i in ix[:cut]:
            a, b, y = fixtures[i]
            rank = [1, 2] if y == 1 else [2, 1] if y == -1 else [1, 1]
            match = Match([Team({p: tr.get(p, prior) for p in team}) for team in (a, b)], rank=rank)
            updated = ts.new_ratings(match, info)
            for team in updated:
                tr.update({p.player_id: r for p, r in team.items()})
            # Average independent cross-team duels against each opposing member.
            delta = {}
            for team, opp, sign in ((a, b, y), (b, a, -y)):
                outcome = {1: WIN, 0: DRAW, -1: LOSE}[sign]
                for p in team:
                    rating = er.get(p, 1500.0)
                    delta[p] = sum(
                        elo.new_rating(rating, er.get(q, 1500.0), outcome).mean - rating
                        for q in opp
                    ) / len(opp)
            for p, d in delta.items():
                er[p] = er.get(p, 1500.0) + d
        row = {}
        for name, ratings in (("trueskill", {p: r.mean for p, r in tr.items()}), ("elo_duels", er)):
            mean = np.mean(list(ratings.values()))
            errors = []
            for i in ix[cut:]:
                a, b, y = fixtures[i]
                gap = sum(ratings.get(p, mean) for p in a) - sum(ratings.get(p, mean) for p in b)
                errors.append((1 - np.sign(gap) * y) / 2)
            row[name] = np.mean(errors)
        results.append(row)
    return {
        "train_percent": pct,
        "errors": results,
        "means": {n: np.mean([r[n] for r in results]) for n in results[0]},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("halo", type=Path)
    p.add_argument("wheel", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    rows = []
    with ProcessPoolExecutor(a.workers) as pool:
        for row in pool.map(split, [(a.halo, a.wheel, pct) for pct in range(10, 100, 10)]):
            rows.append(row)
            a.output.write_text(
                json.dumps(
                    {
                        "data_sha256": hashlib.sha256(a.halo.read_bytes()).hexdigest(),
                        "source_sha256": hashlib.sha256(a.wheel.read_bytes()).hexdigest(),
                        "true_skill_draw_probability": 0.1,
                        "splits": rows,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf8",
            )
