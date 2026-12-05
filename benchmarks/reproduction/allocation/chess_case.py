"""Recompute the original chess Tables 1–2 and initial state CSVs from the released R data."""

import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyreadr


def replay(release):
    expected = [
        0.5962263,
        0.6900235,
        0.7757441,
        0.8436018,
        0.8934602,
        0.9239709,
        0.9358586,
        0.9478876,
    ]
    hashes = {}
    with TemporaryDirectory() as tmp, closing(sqlite3.connect(Path(tmp) / "log.sqlite")) as db:
        for part in (1, 2):
            file = release / f"matchtable_part{part}.Rda"
            with file.open("rb") as stream:
                hashes[file.name] = hashlib.file_digest(stream, "sha256").hexdigest()
            frame = next(iter(pyreadr.read_r(str(file)).values())).drop(columns=["Event"])
            frame = frame[frame.Result != "1/2-1/2"]
            frame.to_sql("games", db, if_exists="append", index=False, chunksize=25000)
            del frame
        db.executescript("""
        CREATE TABLE appearances AS
          SELECT White AS id, UTCDate AS day, UTCTime AS t,
                 WhiteElo + WhiteRatingDiff AS rating, Result='1-0' AS win FROM games
          UNION ALL
          SELECT Black, UTCDate, UTCTime, BlackElo + BlackRatingDiff, Result='0-1' FROM games;
        CREATE INDEX history ON appearances(id, day DESC, t DESC);
        CREATE TABLE ranks AS
          SELECT id, count(*) AS engagement, avg(CASE WHEN reversed <= 3 THEN rating END) AS skill,
                 min(21, max(9, CAST(avg(CASE WHEN reversed <= 3 THEN rating END)/100 AS INTEGER))) AS rank,
                 max(CASE WHEN size-reversed=0 THEN win END) AS w1,
                 max(CASE WHEN size-reversed=1 THEN win END) AS w2,
                 max(CASE WHEN size-reversed=2 THEN win END) AS w3,
                 max(CASE WHEN size-reversed=3 THEN win END) AS w4,
                 max(CASE WHEN size-reversed=4 THEN win END) AS w5
          FROM (SELECT id, rating, win, count(*) OVER (PARTITION BY id) AS size, row_number() OVER
                  (PARTITION BY id ORDER BY day DESC,t DESC,rowid DESC) AS reversed FROM appearances)
          GROUP BY id HAVING count(*) >= 5;
        CREATE UNIQUE INDEX ids ON ranks(id);
        """)
        table = pd.read_sql_query(
            """
            SELECT abs(w.rank-b.rank) AS gap, count(*) AS games,
                   avg((w.rank>b.rank AND Result='1-0') OR
                       (b.rank>w.rank AND Result='0-1')) AS win_probability
            FROM games JOIN ranks w ON White=w.id JOIN ranks b ON Black=b.id
            WHERE abs(w.rank-b.rank) BETWEEN 1 AND 8 GROUP BY gap ORDER BY gap""",
            db,
        )
        counts = {
            "decisive_games": db.execute("SELECT count(*) FROM games").fetchone()[0],
            "focal_players": db.execute("SELECT count(*) FROM ranks").fetchone()[0],
        }
        players = pd.read_sql_query("SELECT * FROM ranks", db)
    table1 = players[["engagement", "skill"]].agg(["mean", "median", "min", "max"]).to_dict()
    active = players[players.engagement > 5]
    words = active[["w1", "w2", "w3", "w4", "w5"]].astype(str).agg("".join, axis=1)
    derived = {"losingstreak": words.str.len() - words.str.rstrip("0").str.len()}
    derived.update({f"winrate_{m - 1}": words.str[-m:] for m in (2, 3, 4)})
    states = {}
    for label, history in derived.items():
        empirical = pd.crosstab(active["rank"], history)
        reference = pd.read_csv(release / f"initialstate_{label}.csv", index_col=0)
        empirical.columns = empirical.columns.astype(str)
        diff = empirical.reindex_like(reference) - reference
        if diff.isna().any().any():
            raise ValueError("rank/state labels differ from release")
        states[label] = {
            "cells": int(diff.size),
            "mismatches": int((diff != 0).sum().sum()),
            "max_absolute_count_difference": int(diff.abs().max().max()),
        }
    table["author_reference"] = expected
    return {
        **counts,
        "source_sha256": hashes,
        "table1": table1,
        "initial_states": states,
        "cells": table.to_dict("records"),
        "max_absolute_difference": (table.win_probability - table.author_reference).abs().max(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(replay(args.release), indent=2) + "\n", encoding="utf8")
