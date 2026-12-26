# SPDX-License-Identifier: Apache-2.0
"""Soft-margin skill rating with the hypernode Laplacian pseudoinverse kernel."""

from inspect import signature

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg
from sklearn.svm import SVR


def _columns(B, labels, regularization=16):
    """Exact player and training-label rows of Delta^+ for each observed outcome."""
    m, n = B.shape
    values, indices = np.unique(labels, return_inverse=True)
    k = len(values)
    L = sparse.csr_matrix((np.ones(m), (np.arange(m), indices)), shape=(m, k))
    A = (B.T @ B + regularization * sparse.eye(n)).tocsr()
    U = np.column_stack((-(B.T @ L).toarray(), -regularization * np.ones(n)))
    H = np.diag([*np.bincount(indices), regularization * n])
    tolerance_kw = "rtol" if "rtol" in signature(cg).parameters else "tol"

    def solve(rhs):
        col, flag = cg(A, rhs, atol=1e-12, **{tolerance_kw: 1e-12})
        if flag:
            raise RuntimeError(f"CG did not converge ({flag})")
        return col

    Z = np.column_stack([solve(col) for col in U.T])
    S = H - U.T @ Z
    vv, V = np.linalg.eigh((S + S.T) / 2)
    keep = vv > max(np.max(np.abs(H)), 1) * 1e-10
    Splus = (V[:, keep] / vv[keep]) @ V[:, keep].T
    N = np.vstack((-Z @ V[:, ~keep], V[:, ~keep]))
    # Project off ker(Delta) before and after the particular Schur-complement solve.
    Q = np.linalg.qr(N, mode="reduced")[0]
    rhs = np.zeros((n + k + 1, k))
    rhs[n : n + k] = np.eye(k)
    rhs -= Q @ (Q.T @ rhs)
    player_part = np.column_stack([solve(col) for col in rhs[:n].T])
    reduced = Splus @ (rhs[n:] - U.T @ player_part)
    solution = np.vstack((player_part - Z @ reduced, reduced))
    return values, solution - Q @ (Q.T @ solution)


def hypernode_svr_skills(fixtures, *, regularization=16, C=1.0, epsilon=0.1):
    """Infer skills from unit-contribution teams and shared absolute-margin outcome nodes.

    Each fixture contains two nonempty, disjoint rosters of distinct player IDs and a
    finite left-minus-right score margin. Negative margins reverse the rosters. Equal
    absolute margins share an outcome vertex, as in Ricatte et al.'s Halo 2 setup.
    Supply positive values for graph regularization and the SVR penalty C.
    The epsilon-insensitive width can be zero.

    Returns a dictionary of fitted skills for observed players, or {} for an empty
    training set. The caller supplies any cold-start value for unseen players.
    """
    if (
        not np.isfinite([regularization, C, epsilon]).all()
        or regularization <= 0
        or C <= 0
        or epsilon < 0
    ):
        raise ValueError("invalid regularization or SVR parameters")
    players = {}
    rows = []
    cols = []
    values = []
    labels = []
    for i, (left, right, score) in enumerate(fixtures):
        left, right = tuple(left), tuple(right)
        if (
            not left
            or not right
            or len(set((*left, *right))) != len(left) + len(right)
            or not np.isfinite(score)
        ):
            raise ValueError(
                "rosters must be non-empty, disjoint and unique, with a finite outcome"
            )
        if score < 0:
            left, right = right, left
        for team, weight in ((left, 1), (right, -1)):
            for player in team:
                rows.append(i)
                cols.append(players.setdefault(player, len(players)))
                values.append(weight)
        labels.append(abs(score))
    if not players:
        return {}
    B = sparse.csr_matrix((values, (rows, cols)), shape=(len(labels), len(players)))
    outcomes, K = _columns(B, labels, regularization)
    n = len(players)
    model = SVR(kernel="precomputed", C=C, epsilon=epsilon).fit(K[n:-1], outcomes)
    return dict(zip(players, model.predict(K[:n])))
