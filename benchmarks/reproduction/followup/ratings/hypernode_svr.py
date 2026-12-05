"""Ricatte et al. Algorithm 1 using the H-SVR pseudoinverse kernel and shared outcome nodes."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits

from gamematch.models.hypernode_svr import _columns, hypernode_svr_skills

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ratings"))
from halo import games


def verify():
    # Include both a balanced singular graph and an unbalanced nonsingular graph.
    for b in ([[1, -1, 0], [0, 1, -1], [0, 1, -1]], [[1, 1, -1], [0, 1, -1], [1, 0, 0]]):
        B = np.array(b)
        L = np.array([[1, 0], [0, 1], [0, 1]])
        G = np.block(
            [[B, -L, np.zeros((3, 1))], [-4 * np.eye(3), np.zeros((3, 2)), 4 * np.ones((3, 1))]]
        )
        _, actual = _columns(sparse.csr_matrix(B), [0, 1, 1])
        np.testing.assert_allclose(actual, np.linalg.pinv(G.T @ G)[:, 3:5], rtol=1e-7, atol=1e-7)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("halo", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    verify()
    fixtures = []
    for (left, ls), (right, rs) in games(a.halo):
        fixtures.append((left, right, int(np.sign(ls - rs))))
    results = []
    with threadpool_limits(1):
        for pct in range(10, 100, 10):
            errs = []
            for seed in range(10):
                ix = np.random.default_rng(20261206 + pct * 10 + seed).permutation(len(fixtures))
                cut = len(ix) * pct // 100
                skills = hypernode_svr_skills(fixtures[i] for i in ix[:cut])
                mean = np.mean(list(skills.values()))
                errors = []
                for i in ix[cut:]:
                    left, right, score = fixtures[i]
                    gap = sum(skills.get(p, mean) for p in left) - sum(
                        skills.get(p, mean) for p in right
                    )
                    errors.append((1 - np.sign(gap) * score) / 2)
                errs.append(float(np.mean(errors)))
            results.append({"train_percent": pct, "errors": errs, "mean": np.mean(errs)})
    a.output.write_text(
        json.dumps(
            {
                "sha256": hashlib.sha256(a.halo.read_bytes()).hexdigest(),
                "games": len(fixtures),
                "mu_over_n": 16,
                "C": 1,
                "epsilon": 0.1,
                "results": results,
            },
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )
