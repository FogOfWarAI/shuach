"""Validate within-match performance ranking against Cricsheet's recorded IPL awards."""

import argparse
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SOURCE = "https://cricsheet.org/downloads/ipl_json.zip"
SNAPSHOT = "46ff2f5e41147510a55502e52ea8761b216a319974cad907d6ff2d8c2d4be495"


def roster(game):
    info = game["info"]
    awards = set(info.get("player_of_match", []))
    winner = info["outcome"].get("winner")
    if not winner or len(awards) != 1:
        return []
    players = {name: team for team, names in info["players"].items() for name in names}
    if not awards <= players.keys():
        return []
    stats = {name: Counter() for name in players}
    for innings in game["innings"]:
        for over in innings.get("overs", []):
            for ball in over["deliveries"]:
                batter, bowler = ball["batter"], ball["bowler"]
                if batter not in stats or bowler not in stats:
                    raise ValueError("Missing roster player")
                runs = ball["runs"]["batter"]
                stats[batter]["runs"] += runs
                stats[batter]["boundaries"] += int(
                    runs in (4, 6) and not ball.get("non_boundary", False)
                )
                stats[bowler]["deliveries"] += 1
                stats[bowler]["charged_runs"] += ball["runs"]["total"] - sum(
                    ball.get("extras", {}).get(e, 0) for e in ("byes", "legbyes", "penalty")
                )
                for out in ball.get("wickets", []):
                    if out["kind"] in {
                        "bowled",
                        "caught",
                        "caught and bowled",
                        "lbw",
                        "stumped",
                        "hit wicket",
                    }:
                        stats[bowler]["wickets"] += 1
                    for fielder in out.get("fielders", []):
                        if fielder.get("name") in stats:
                            stats[fielder["name"]]["dismissals_assisted"] += 1
    columns = ["runs", "boundaries", "deliveries", "charged_runs", "wickets", "dismissals_assisted"]
    return [
        {
            "winner": int(team == winner),
            "award": int(player in awards),
            "date": info["dates"][0],
            **{k: stats[player][k] for k in columns},
        }
        for player, team in players.items()
    ]


def top_one(frame, score):
    frame = frame.assign(score=score)
    leaders = frame.loc[frame.score == frame.groupby("match").score.transform("max")]
    return float(leaders.groupby("match").award.mean().mean())


def evaluate(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with zipfile.ZipFile(path) as z:
        rows = []
        names = [n for n in z.namelist() if n.endswith(".json")]
        in_period = 0
        for name in sorted(names):
            game = json.loads(z.read(name))
            if game["info"]["dates"][0] <= "2026-05-31":
                in_period += 1
                rows.extend(dict(row, match=name) for row in roster(game))
    data = pd.DataFrame(rows)
    train = data.loc[data.date < "2020-01-01"]
    test = data.loc[data.date >= "2020-01-01"]
    scores = {"uniform_roster": top_one(test, 0), "winning_roster": top_one(test, test.winner)}
    for name, features in {
        "batting_only": ["runs", "boundaries"],
        "batting_bowling_fielding": [
            "runs",
            "boundaries",
            "deliveries",
            "charged_runs",
            "wickets",
            "dismissals_assisted",
        ],
        "plus_team_outcome": [
            "runs",
            "boundaries",
            "deliveries",
            "charged_runs",
            "wickets",
            "dismissals_assisted",
            "winner",
        ],
    }.items():
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300))
        model.fit(train[features], train.award)
        scores[name] = top_one(test, model.predict_proba(test[features])[:, 1])
    return {
        "source": SOURCE,
        "sha256": digest,
        "matches_original_snapshot": digest == SNAPSHOT,
        "matches_in_download": len(names),
        "matches_through_2026_05_31": in_period,
        "matches_scored": int(data.match.nunique()),
        "matches_without_single_linkable_award_or_win": in_period - int(data.match.nunique()),
        "train_matches": int(train.match.nunique()),
        "test_matches": int(test.match.nunique()),
        "test_candidates": len(test),
        "test_dates": [test.date.min(), test.date.max()],
        "matches_with_losing_team_award_in_test": int(
            test.loc[(test.winner == 0) & (test.award == 1)].shape[0]
        ),
        "top_one_with_uniform_tie_break": scores,
        "scope": "Retrospective, after-match individual ranking using actions and a separately recorded player-of-match award. Includes all named roster members and both teams. Uniform ties are scored in expectation. Attribution labels are awards and may reflect judges' preferences. Cricket transfers individual contributions to a verifiable competitive-team setting.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("zipfile", type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    result = evaluate(args.zipfile)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
