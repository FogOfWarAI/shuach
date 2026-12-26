# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest
from scipy.linalg import expm

from gamematch.models.state_space import DiscreteSkillFilter, ParticleSkillFilter


@pytest.mark.parametrize("factory", [DiscreteSkillFilter, ParticleSkillFilter])
def test_forecast_and_update(factory):
    m = factory()
    p = m.probabilities("a", "b", 1)
    np.testing.assert_allclose([p.sum(), p[0]], [1.0, p[2]])
    assert m.state == {}
    for day in range(1, 5):
        m.update("a", "b", day, 2)
    p = m.probabilities("a", "b", 6)
    np.testing.assert_allclose(p, m.probabilities("b", "a", 6)[::-1], atol=1e-12)
    assert p[2] > p[0]
    with pytest.raises(ValueError):
        m.update("a", "b", 2, 1)


def test_discrete_transition_matches_generator_exponential():
    m = DiscreteSkillFilter(bins=7, spacing=1)
    q = (np.eye(7, k=1) + np.eye(7, k=-1)) / 2
    q -= np.diag(q.sum(1))
    initial = np.eye(7)[3]
    np.testing.assert_allclose(m._transition(initial, 2.0), initial @ expm(2 * q), atol=1e-12)
