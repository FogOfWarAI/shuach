"""Cited discrating solvers on the same observed Blotto pairs as ordinal_game.py."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def evaluate(checkout, path):
    sys.path.insert(0, str(checkout))
    from discrating.solvers import solver
    from discrating.utils import get_energy

    p = np.load(path, allow_pickle=False)
    i, j = np.triu_indices(len(p), 1)
    out = []
    for seed in [1, 2, 3]:
        mask = np.ones_like(p, dtype=bool)
        pick = np.random.default_rng(seed).choice(len(i), size=round(0.1 * len(i)), replace=False)
        mask[i[pick], j[pick]] = mask[j[pick], i[pick]] = False
        row = {"seed": seed}
        for label, loss, model, k in [
            ("elo", "log", "elo", 1),
            ("normal", "log", "extended_elo", 3),
            ("melo", "squared", "balduzzi_2018", 3),
        ]:
            us, vs, _, _ = solver(
                (p + 1) / 2,
                mask=mask,
                loss_name=loss,
                model=model,
                maxiter=1000,
                n_components=k,
                max_alt_min=100,
                rng=np.random.RandomState(seed),
            )
            prediction = get_energy(us, vs)
            row[label] = {}
            for key, subset in [("train", mask), ("test", ~mask), ("all", np.ones_like(mask))]:
                score = subset & (p != 0)
                row[label][key] = float(np.mean(np.sign(prediction[score]) == np.sign(p[score])))
        out.append(row)
    return {
        "source": "https://github.com/QB3/discrating",
        "matrix_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "source_solver_sha256": hashlib.sha256(
            (checkout / "discrating/solvers.py").read_bytes()
        ).hexdigest(),
        "runs": out,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout", type=Path)
    p.add_argument("matrix", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(
        json.dumps(evaluate(args.checkout, args.matrix), indent=2) + "\n", encoding="utf-8"
    )
