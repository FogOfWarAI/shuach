"""Single-game masked-rating assessment on a checksum-pinned prefix of CSSLab chess moves."""

import argparse
import bz2
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gamematch.models.dd_elo import DDElo

DIGEST = "db10cdb8276fbbc2d4139476ce9d973e64bbff2b911c100a69b3eb34c5c3deab"


def evaluate(path):
    compressed = path.read_bytes()
    if hashlib.sha256(compressed).hexdigest() != DIGEST:
        raise ValueError("expected bytes 0 through 1048575 of the January 2019 archive")
    data = bz2.BZ2Decompressor().decompress(compressed)
    df = pd.read_csv(io.BytesIO(data[:data.rfind(b"\n")]), usecols=[
        "game_id", "type", "white_elo", "black_elo", "move_ply", "cp_loss", "num_ply",
        "white_active", "result"])
    errors = []
    for _, game in df.groupby("game_id", sort=False):
        row = game.iloc[0]
        if row["type"] not in ("Rapid", "Classical") or len(game) != row.num_ply:
            continue
        losses = pd.to_numeric(game.cp_loss, errors="coerce").to_numpy()
        if not np.isfinite(losses).all() or not np.array_equal(game.move_ply, np.arange(len(game))):
            continue
        y = {"1-0": 1., "1/2-1/2": .5, "0-1": 0.}[row.result]
        # Losses in the export are pawn units. Engine noise can yield negative losses.
        for white in (True, False):
            target, opponent = ((row.white_elo, row.black_elo) if white else
                                (row.black_elo, row.white_elo))
            updated = DDElo().update(opponent, y if white else 1-y,
                                     zip(game.white_active == white, 100*losses.clip(0)))
            errors.append([abs(target-v) for v in (1500., updated.elo, updated.rating)])
    sample = np.array(errors)
    return {"sha256": DIGEST, "games": len(errors)//2,
            "target": "masked published pregame rating inferred after one game",
            "mae_elo_points": dict(zip(("initial_1500", "result_only", "dd_elo"),
                                       sample.mean(axis=0).tolist()))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(evaluate(args.archive), indent=2) + "\n",
                           encoding="utf-8", newline="\n")
