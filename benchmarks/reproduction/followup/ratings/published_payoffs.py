"""Read the Czarnecki supplementary payoff matrices and check the nine local game inputs."""

import argparse
import hashlib
import json
import pickle
import zipfile
from pathlib import Path

import numpy as np

GAMES = (
    "connect_four",
    "5,3-Blotto",
    "tic_tac_toe",
    "Kuhn-poker",
    "AlphaStar",
    "quoridor(board_size=4)",
    "Blotto",
    "go(board_size=4,komi=6.5)",
    "hex(board_size=3)",
)


class MatrixReader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in {
            ("numpy.core.multiarray", "_reconstruct"),
            ("numpy", "ndarray"),
            ("numpy", "dtype"),
            ("_codecs", "encode"),
        }:
            return super().find_class(module, name)
        raise ValueError(f"unexpected global in payoff archive: {module}.{name}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("mirror", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    with zipfile.ZipFile(a.archive) as z, z.open("spinning_top_payoffs.pkl") as stream:
        games = MatrixReader(stream).load()
    a.dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in GAMES:
        key = next(
            (k for k in games if k.lower().replace(" ", "_") == name.lower().replace(" ", "_")),
            None,
        )
        if key is None:
            raise KeyError((name, list(games)))
        mat = games[key]
        if (
            mat.ndim != 2
            or not np.isfinite(mat).all()
            or not np.allclose(mat + mat.T, 0, atol=1e-5)
        ):
            raise ValueError((name, mat.shape, float(mat.min()), float(mat.max())))
        target = a.dest / (name + ".npy")
        np.save(target, mat)
        other = np.load(a.mirror / (name + ".npy"), allow_pickle=False)
        rows.append(
            {
                "game": name,
                "supplement_name": key,
                "original_players": len(mat),
                "mirror_players": len(other),
                "equal_values": mat.shape == other.shape and bool(np.array_equal(mat, other)),
                "npy_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            }
        )
    a.output.write_text(
        json.dumps(
            {"archive_sha256": hashlib.sha256(a.archive.read_bytes()).hexdigest(), "games": rows},
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )
