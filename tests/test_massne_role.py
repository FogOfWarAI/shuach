# SPDX-License-Identifier: Apache-2.0
import pytest

from gamematch.models.role_preference import RolePreference


def test_massne_zero_teams_swap_and_monotone_penalty():
    torch = pytest.importorskip("torch")
    from gamematch.models.massne import MassNE

    torch.manual_seed(12)
    model = MassNE(3, max_count=4).eval()
    a = torch.tensor([[0, 0, 0], [1, 0, 4]])
    b = torch.tensor([[0, 0, 0], [2, 3, 1]])
    assert model(a, b)[0].item() == 0
    assert torch.allclose(model(a, b), -model(b, a), atol=1e-6)
    with torch.no_grad():
        model.utilities[2, 0, 1] = 0.1
    assert model.monotonicity_loss().item() == pytest.approx(0.4)
    with pytest.raises(ValueError):
        model(a + 5, b)


def test_roles_only_use_previous_matches_and_require_unique_mode():
    roles = RolePreference(window=3, minimum=2)
    assert roles.count([("p1", "mid")]) is None
    for role in ("mid", "support"):
        roles.observe([("p1", role)])
    assert roles.count([("p1", "mid")]) == 0
    roles.observe([("p1", "mid")])
    assert roles.count([("p1", "mid")]) == 1
    roles.observe([("p1", "support")])
    assert roles.count([("p1", "support")]) == 1
