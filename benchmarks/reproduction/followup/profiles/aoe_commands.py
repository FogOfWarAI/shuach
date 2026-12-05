"""Join historical AoE II replay command rates to later team results (records 5 and 33)."""

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def rates(path):
    con = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    # OCEL stores timestamps in a different table for each event type.
    con.execute("create temp table clocks(event text primary key, time text, command integer)")
    for label, table in con.execute("select * from event_map_type").fetchall():
        if not table.isalnum():
            raise ValueError("unexpected OCEL table mapping")
        issued = label.startswith(("Command ", "Gather ", "Set Gather Point "))
        con.execute(
            f'insert into clocks select ocel_id,ocel_time,? from "event_{table}"', [int(issued)]
        )
    con.execute("""create temp table games as
        select link.ocel_object_id game,min(c.time) start,max(c.time) finish
        from event_object link join clocks c on c.event=link.ocel_event_id
        join object_Match m on m.ocel_id=link.ocel_object_id group by link.ocel_object_id""")
    raw = pd.read_sql_query(
        """select session.ocel_object_id as session,count(*) as commands,
              g.start,g.finish from clocks c
              join event_object session on c.event=session.ocel_event_id and session.ocel_object_id glob 'S[0-9]*'
              join object_Session s on s.ocel_id=session.ocel_object_id
              join games g on g.game='M'||substr(session.ocel_object_id,2,instr(session.ocel_object_id,'_')-2)
              where c.command=1 group by session.ocel_object_id,g.start,g.finish""",
        con,
    )
    matches = con.execute("select count(*) from games").fetchone()[0]
    con.close()
    raw["player"] = raw.session.str.split("_").str[-1].astype(int)
    raw["minutes"] = (
        pd.to_datetime(raw.finish) - pd.to_datetime(raw.start)
    ).dt.total_seconds() / 60
    raw = raw[raw.minutes > 0]
    pooled = raw.groupby("player")[["commands", "minutes"]].sum()
    return pooled.commands / pooled.minutes, {
        "ocel_games": matches,
        "sessions_with_commands": len(raw),
        "unique_players": len(pooled),
        "last_event": raw.finish.max(),
        "counted_commands": int(raw.commands.sum()),
    }


def evaluate(events, matches):
    measured, meta = rates(events)
    frames = []
    solo = {}
    digests = {}
    # Keep precisely the same date manifests as the earlier AoE benchmark.
    for path in sorted(matches.glob("match-*.parquet")):
        date = path.stem.removeprefix("match-")
        if not "2025-12-01" <= date <= "2026-01-12":
            continue
        with path.open("rb") as f:
            digests[path.name] = hashlib.file_digest(f, "sha256").hexdigest()
        df = pd.read_parquet(
            path,
            columns=[
                "matchId",
                "profileId",
                "leaderboard",
                "rating",
                "finished",
                "started",
                "team",
                "won",
            ],
        )
        if date < "2026-01-04":
            df = df[
                (df.leaderboard == "rm_1v1")
                & df.rating.notna()
                & (df.finished < pd.Timestamp("2026-01-04", tz="UTC"))
            ]
            last = df.sort_values("finished").drop_duplicates("profileId", keep="last")
            solo.update(dict(zip(last.profileId, last.rating)))
        else:
            frames.append(
                df[(df.leaderboard == "rm_team") & df.team.notna() & df.won.notna()].assign(
                    day=date
                )
            )
    df = pd.concat(frames).drop_duplicates(["matchId", "profileId"]).copy()
    if meta["last_event"][:10] >= df.day.min():
        raise ValueError("command data overlap the evaluation period")
    df["known"] = df.profileId.isin(measured.index)
    df["rate"] = df.profileId.map(measured).fillna(measured.median())
    df["elo"] = df.profileId.map(solo).fillna(np.median(list(solo.values())))
    group = df.groupby(["day", "matchId", "team"])
    roster = group.agg(
        size=("profileId", "size"),
        won=("won", "first"),
        labels=("won", "nunique"),
        known=("known", "sum"),
        rate=("rate", "mean"),
        elo=("elo", "mean"),
    )
    games = roster.groupby(level=[0, 1]).agg(
        teams=("won", "size"),
        wins=("won", "sum"),
        distinct=("size", "nunique"),
        size=("size", "first"),
        labels=("labels", "max"),
    )
    valid = games.index[
        (games.teams == 2)
        & (games.wins == 1)
        & (games.distinct == 1)
        & games["size"].isin([2, 3, 4])
        & (games.labels == 1)
    ]
    sides = roster.reset_index("team").loc[valid].sort_index(kind="stable")
    a, b = sides.iloc[::2], sides.iloc[1::2]
    know = a.known + b.known
    x = np.c_[a.elo - b.elo, a.known - b.known, a.rate - b.rate]
    y = a.won.astype(int).to_numpy()
    day = a.index.get_level_values(0)
    rows = {}
    for name, sel in (("all", np.ones(len(y), bool)), ("has_measured_player", know.to_numpy() > 0)):
        train = (day < "2026-01-11") & sel
        test = (day >= "2026-01-11") & sel
        metrics = {}
        if np.unique(y[train]).size == 2 and np.unique(y[test]).size == 2:
            for key, k in (
                ("solo_elo", 1),
                ("elo_and_coverage", 2),
                ("elo_coverage_command_rate", 3),
            ):
                model = make_pipeline(StandardScaler(), LogisticRegression()).fit(
                    x[train, :k], y[train]
                )
                p = model.predict_proba(x[test, :k])[:, 1]
                metrics[key] = {"log_loss": log_loss(y[test], p), "auc": roc_auc_score(y[test], p)}
        rows[name] = {
            "train_games": int(train.sum()),
            "test_games": int(test.sum()),
            "metrics": metrics,
        }
    with events.open("rb") as f:
        event_sha = hashlib.file_digest(f, "sha256").hexdigest()
    return {
        **meta,
        "ocel_sha256": event_sha,
        "parquet_sha256": digests,
        "team_players_linked_to_ocel": int(df.loc[df.known, "profileId"].nunique()),
        "holdout": rows,
        "source": "https://zenodo.org/records/13365584",
        "measure": "Player-issued command, gather and gather-point records per minute between first and last logged match event. Missing rates use the earlier OCEL median. This omits unrecorded input classes and does not recreate the author's eAPM filter.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("events", type=Path)
    p.add_argument("matches", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.write_text(
        json.dumps(evaluate(a.events, a.matches), indent=2, allow_nan=False) + "\n",
        encoding="utf8",
        newline="\n",
    )
