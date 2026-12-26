# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest

from gamematch.models.luck_depth import LuckDepth
from gamematch.models.skill_decomposition import HYPOTHESES, SkillDecomposition


def test_luck_prediction_integrates_new_players_and_swaps_sides():
    model = LuckDepth().fit([("a", "b")] * 20 + [("b", "a")] * 2, warmup=50, draws=80, seed=12)
    pairs = [("a", "b"), ("b", "a"), ("new", "a"), ("a", "new"), ("x", "y")]
    p = model.probabilities(pairs)
    assert 0.5 < p[0] < 1
    np.testing.assert_allclose(p[0] + p[1], 1)
    np.testing.assert_allclose(p[2] + p[3], 1)
    assert p[-1] == 0.5


@pytest.mark.parametrize("hypothesis", HYPOTHESES)
def test_seven_roster_models_share_side_symmetry(hypothesis):
    a = [(1, "m"), (2, "n")]
    b = [(3, "p"), (4, "q")]
    model = SkillDecomposition(hypothesis).fit([(a, b), (b, a)], [1, 0])
    p, q, unknown = model.probabilities([(a, b), (b, a), ([(8, "v")], [(9, "z")])])
    assert p > 0.5
    np.testing.assert_allclose(p + q, 1)
    assert unknown == 0.5
