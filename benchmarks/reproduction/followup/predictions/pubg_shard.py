"""DeepSkill's six families on complete, valid squads in PUBG aggregate shard zero."""

import argparse
import hashlib
import json
from pathlib import Path

import duckdb
import numpy as np
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error
from threadpoolctl import threadpool_limits

from gamematch.models.telemetry_evidence import team_evidence_models

SHA = "63d437f51455b32c2dc58f730a5e891dbc38a8b834825ff9beb2306174b77f69"
METRICS = ["assists", "dbno", "dist_ride", "dist_walk", "dmg", "kills"]


def score(y, p):
    return {
        "mae": float(mean_absolute_error(y, p)),
        "balanced_accuracy": float(balanced_accuracy_score(y >= 0.5, p >= 0.5)),
    }


def evaluate(path, work, full_boosting=False):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA:
            raise ValueError("Unexpected PUBG aggregate shard")
    work.mkdir(exist_ok=True, parents=True)
    db = duckdb.connect()
    db.execute("SET memory_limit='1500MB'")
    db.execute("SET threads=2")
    db.execute("SET temp_directory=?", [str(work)])
    means = ", ".join(f"AVG(player_{m}) AS {m}" for m in METRICS)
    teams = db.execute(
        f"""
        SELECT date, match_id, team_id, MIN(party_size)::TINYINT party,
            (1 - (MIN(team_placement)-1.0) / (MIN(game_size)-1))::FLOAT y, {means}
        FROM read_csv(?, header=true, all_varchar=false) WHERE party_size IN (2,4)
        GROUP BY date, match_id, team_id
        HAVING COUNT(*)=MIN(party_size) AND COUNT(DISTINCT player_name)=MIN(party_size)
            AND MIN(game_size)=MAX(game_size) AND MIN(game_size)>1
            AND MIN(party_size)=MAX(party_size) AND MIN(team_placement)=MAX(team_placement)
            AND MIN(team_placement) BETWEEN 1 AND MIN(game_size)
        ORDER BY date, match_id, team_id""",
        [str(path)],
    ).df()
    db.close()
    teams = teams.dropna()
    games = teams[["date", "match_id"]].drop_duplicates()
    if games.match_id.duplicated().any():
        raise ValueError("A match ID spans more than one start time")
    cutoff = games.date.iloc[len(games) * 4 // 5]
    train = teams.date < cutoff
    test = ~train
    # Sample complete train fixtures so both modes and intra-game dependence survive.
    ids = games.loc[games.date < cutoff, "match_id"]
    if not full_boosting:
        ids = ids.sample(n=min(4000, len(ids)), random_state=42)
    fit = teams.match_id.isin(ids)
    x = teams[METRICS].to_numpy(dtype=np.float32)
    y = teams.y.to_numpy()
    metrics = {}
    with threadpool_limits(limits=2):
        for name, model in {"training_median": None, **team_evidence_models(42)}.items():
            if full_boosting and name not in {"training_median", "xgboost", "lightgbm", "catboost"}:
                continue
            if model is None:
                pred = np.full(test.sum(), np.median(y[fit]))
            else:
                pred = model.fit(x[fit], y[fit]).predict(x[test])
            metrics[name] = {
                "all": score(y[test], pred),
                **{
                    str(p): score(y[test][ix], pred[ix])
                    for p in (2, 4)
                    if (ix := (teams.loc[test, "party"].to_numpy() == p)).any()
                },
            }
    return {
        "record": 83,
        "source_sha256": SHA,
        "cutoff": str(cutoff),
        "games": len(games),
        "train_games": int((games.date < cutoff).sum()),
        "fit_games": len(ids),
        "test_games": int((games.date >= cutoff).sum()),
        "eligible_teams": len(teams),
        "fit_teams": int(fit.sum()),
        "test_teams": int(test.sum()),
        "metrics": metrics,
        "endpoint": "Single-match normalized placement. Complete squad means include end-of-game observations. No author novice/expert labels.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("csv", "spill", "output"):
        p.add_argument(field, type=Path)
    p.add_argument("--full-boosting", action="store_true")
    a = p.parse_args()
    a.output.write_text(
        json.dumps(evaluate(a.csv, a.spill, a.full_boosting), indent=2) + "\n", encoding="utf-8"
    )
