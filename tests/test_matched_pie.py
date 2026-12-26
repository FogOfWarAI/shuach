# SPDX-License-Identifier: Apache-2.0
"""The Overwatch adapter's active-row SGD must agree with full-table team PIE."""

import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from gamematch.models.pie import PIERating  # noqa: E402


def test_online_pie_draws_and_reused_players_match_dense_sgd():
    module_path = Path(__file__).resolve().parents[1] / "benchmarks/matched/overwatch_comparison.py"
    spec = importlib.util.spec_from_file_location("matched_overwatch", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    online = module.OnlineTeamPIE(seed=4)
    dense = PIERating(18)
    dense.rating_encoder.load_state_dict(online.model.rating_encoder.state_dict())
    dense.weight_encoder.load_state_dict(online.model.weight_encoder.state_dict())
    with torch.no_grad():
        dense.skills.weight.zero_()
    optimizer = torch.optim.SGD(dense.parameters(), lr=0.01)
    teams = (tuple(range(6)), tuple(range(6, 12)))
    mixed = (tuple(range(3, 9)), tuple(range(12, 18)))
    for fixture, outcome in [(teams, 2), (mixed, 1), (teams[::-1], 0), (mixed, 2)]:
        ids = torch.tensor(fixture).unsqueeze(0)
        left, right = dense.team_logits(ids)[0]
        assert online.features(fixture) == pytest.approx((left - right).item(), abs=1e-6)
        online.update(fixture, outcome)
        optimizer.zero_grad()
        target = left.new_tensor([outcome / 2, 1 - outcome / 2])
        loss = -(target * torch.stack((left, right)).log_softmax(0)).sum()
        loss.backward()
        optimizer.step()
        for player, index in online.ids.items():
            torch.testing.assert_close(
                torch.from_numpy(online.skills[index]), dense.skills.weight[player + 1]
            )
