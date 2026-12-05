"""Run all five authors' chess test filters using the published abile checkout."""

import argparse
import hashlib
import json
import runpy
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np
import pandas as pd


def evaluate(checkout, path):
    raw = pd.read_csv(path)

    def load_chess(start_date, end_date):
        epoch = pd.Timestamp("2015-12-31")
        rows = raw.assign(Timestamp=pd.to_datetime(raw.date, format="%Y-%m-%d"))
        ids = {p: i for i, p in enumerate(sorted(set(rows.white) | set(rows.black)))}
        rows = rows[(rows.Timestamp > start_date) & (rows.Timestamp <= end_date)].sort_values(
            "Timestamp"
        )
        return (
            jnp.array((rows.Timestamp - epoch).dt.days.to_numpy()),
            jnp.array(rows[["white", "black"]].apply(lambda x: x.map(ids)).to_numpy()),
            jnp.array(np.select([rows.result == "1-0", rows.result == "0-1"], [1, 2], default=0)),
            {i: p for p, i in ids.items()},
            ids,
        )

    module = ModuleType("datasets.chess")
    module.load_chess = load_chess
    sys.path.insert(0, str(checkout))
    with patch.dict(sys.modules, {"datasets.chess": module}):
        recorded = runpy.run_path(str(checkout / "simulations/chess_test.py"))
    return {
        "data_url": "https://raw.githubusercontent.com/huffyhenry/forecasting-candidates/master/data/games.csv",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "abile_revision": "a10fb8c328fdb088fdbafd3f82bb537d89d67bb6",
        "train": int(recorded["test_start_ind"]),
        "test": int(recorded["n_test_matches"]),
        "filters": recorded["nlls"]
        .astype({"Train NLL": float, "Test NLL": float})
        .to_dict("records"),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("abile", type=Path)
    p.add_argument("chess_csv", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(
        json.dumps(evaluate(args.abile, args.chess_csv), indent=2) + "\n", encoding="utf-8"
    )
