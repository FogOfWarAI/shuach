# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest
from scipy import sparse
from sklearn.svm import SVR

from gamematch.models.hypernode_svr import _columns, hypernode_svr_skills


@pytest.mark.parametrize("last", ([0, 1, -1], [1, 0, 0]))
def test_sparse_pseudoinverse_matches_dense_for_balanced_and_unequal_rosters(last):
    design = np.array([[1, -1, 0], [0, 1, -1], last])
    labels = np.array([[1, 0], [0, 1], [0, 1]])
    g = np.block(
        [
            [design, -labels, np.zeros((3, 1))],
            [-4 * np.eye(3), np.zeros((3, 2)), 4 * np.ones((3, 1))],
        ]
    )
    _, actual = _columns(sparse.csr_matrix(design), [0, 1, 1])
    np.testing.assert_allclose(actual, np.linalg.pinv(g.T @ g)[:, 3:5], atol=1e-7)


def test_sign_orientation_and_shared_outcome_vertices():
    fixtures = [(["a"], ["b"], 0), (["b"], ["c"], 1), (["c"], ["b"], -1)]
    ratings = hypernode_svr_skills(fixtures)
    design = np.array([[1, -1, 0], [0, 1, -1], [0, 1, -1]])
    _, kernel = _columns(sparse.csr_matrix(design), [0, 1, 1])
    expected = SVR(kernel="precomputed").fit(kernel[3:-1], [0, 1]).predict(kernel[:3])
    np.testing.assert_allclose([ratings[p] for p in "abc"], expected)
    with pytest.raises(ValueError):
        hypernode_svr_skills([(["a"], ["a"], 1)])
    assert hypernode_svr_skills([]) == {}
