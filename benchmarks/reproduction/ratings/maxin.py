"""One published MaxIn-Elo parameter-grid point, all five seeds, versus uniform duels."""

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.linear_model import LogisticRegression


def evaluate(checkout):
    sys.path.insert(0, str(checkout / "src"))
    import MaxInELO
    from mrandom import Rand

    # Current sklearn spells the original no-penalty setting as Python None.
    def logistic(**kwargs):
        kwargs["penalty"] = None
        return LogisticRegression(**kwargs)

    out = []
    for game in ("Elo game", "Elo game + noise=0.1"):
        path = checkout / "src/games" / f"{game}.npy"
        matrix = np.load(path, allow_pickle=False)
        for label, cls in [("maxin", MaxInELO.MaxInELO), ("random", Rand)]:
            vals = []
            for seed in range(1, 6):
                np.random.seed(seed)
                random.seed(seed)
                model = cls(len(matrix), 2000, 1, (matrix + 1) / 2, 0)
                with (
                    patch.object(MaxInELO, "LogisticRegression", logistic),
                    patch.object(time, "clock", time.perf_counter, create=True),
                ):
                    _, _, trace, _ = model.sampling(
                        1 if label == "maxin" else 0,
                        0.1,
                        int(0.7 * max(len(matrix), np.log(2000))),
                        0,
                        1,
                        save_rate=1,
                    )
                vals.append(
                    {
                        "seed": seed,
                        "final_reciprocal_rank": float(trace[0][-1]),
                        "final_regret": float(trace[1][-1]),
                    }
                )
            out.append(
                {
                    "game": game,
                    "players": len(matrix),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "method": label,
                    "results": vals,
                }
            )
    return {
        "source": "https://github.com/yanxue7/MaxIn-Elo",
        "rounds": 2000,
        "alpha": 1,
        "eta": 0.1,
        "delta": 1,
        "C": 0.7,
        "runs": out,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(json.dumps(evaluate(args.checkout), indent=2) + "\n", encoding="utf-8")
