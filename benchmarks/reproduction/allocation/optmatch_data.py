"""Recompute the author site's displayed LoL synergy and suppression counts."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


def replay(data, reference):
    rows = []
    for line in reference.read_text(encoding="utf8").splitlines():
        cells = line.strip().strip("|").split("|")
        if len(cells) != 4 or not cells[0].strip().startswith("("):
            continue
        groups = [tuple(map(int, re.findall(r"\d+", x))) for x in cells[0].split("->")]
        counts = [int(cell.replace(",", "").strip()) for cell in cells[2:]]
        rows.append((groups, float(cells[1]), counts))
    totals = np.zeros((len(rows), 2), dtype=np.int64)
    ids = set()
    excluded = []
    unique_champions = set()
    for batch in pd.read_csv(
        data, sep="|", chunksize=100000, usecols=["gameId", "championId", "teamId", "win"]
    ):
        # The release stores ten rows in side order for every game.
        games = batch.gameId.to_numpy().reshape(-1, 10)
        teams = batch.teamId.to_numpy().reshape(-1, 2, 5)
        results = batch.win.to_numpy().reshape(-1, 2, 5)
        champions = batch.championId.to_numpy().reshape(-1, 2, 5)
        if not (games == games[:, :1]).all():
            raise ValueError("release no longer has ten consecutive rows per game")
        valid = (
            (teams == teams[:, :, :1]).all(axis=(1, 2))
            & (results == results[:, :, :1]).all(axis=(1, 2))
            & (results[:, 0, 0] != results[:, 1, 0])
        )
        excluded.extend(games[~valid, 0].tolist())
        champions, results = champions[valid], results[valid]
        ids.update(games[valid, 0].tolist())
        unique_champions.update(np.unique(champions).tolist())
        has = {
            i: (champions == i).any(axis=2)
            for groups, _, _ in rows
            for group in groups
            for i in group
        }
        for i, (groups, _, _) in enumerate(rows):
            mask = np.logical_and.reduce([has[h] for h in groups[0]])
            if len(groups) == 2:
                mask &= np.logical_and.reduce([has[h][:, ::-1] for h in groups[1]])
            totals[i] += [np.sum(mask * results[:, :, 0]), np.sum(mask)]
    output = [
        {
            "heroes": groups,
            "wins": int(wins),
            "total": int(total),
            "win_rate": wins / total if total else None,
            "published_rate": rate,
            "published_counts": published,
        }
        for (groups, rate, published), (wins, total) in zip(rows, totals)
    ]
    with data.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "sha256": digest,
        "games": len(ids),
        "malformed_game_ids": excluded,
        "distinct_champions": len(unique_champions),
        "verified_count_pairs": sum(
            x["published_counts"] == [x["wins"], x["total"]] for x in output
        ),
        "rows": output,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(replay(args.data, args.reference), indent=2) + "\n")
