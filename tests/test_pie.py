# SPDX-License-Identifier: Apache-2.0
import pytest

torch = pytest.importorskip("torch")

from gamematch.models.pie import PIERating  # noqa: E402 (optional neural dependency)


def test_player_logits_have_context_and_ignore_slot_order_and_padding():
    torch.manual_seed(31)
    model = PIERating(6, dimension=4)
    match = torch.tensor([0, 1, 2])
    reference = model.player_logits(match)
    order = torch.tensor([2, 0, 1])
    torch.testing.assert_close(model.player_logits(match[order]), reference[order])
    padded = model.player_logits(torch.tensor([0, -1, 1, 2]))
    torch.testing.assert_close(padded[[0, 2, 3]], reference)
    assert padded.softmax(-1)[1] == 0
    assert not torch.isclose(model.player_logits(torch.tensor([0, 3, 4]))[0], reference[0])


def test_team_equations_and_gradient_update():
    torch.manual_seed(7)
    model = PIERating(9, layers=2)
    teams = torch.tensor([[0, 1, 2], [3, 4, -1], [5, -1, -1]])
    ratings, weights = model.team_components(teams)
    assert ((weights[teams >= 0] > 0) & (weights[teams >= 0] < 1)).all()
    assert (weights[teams == -1] == 0).all()
    logits = model.team_logits(teams)
    torch.testing.assert_close(logits, (ratings * weights).sum(-1))
    (partial,) = torch.autograd.grad((ratings * weights.detach()).sum(), ratings)
    torch.testing.assert_close(partial, weights)
    torch.testing.assert_close(model.team_logits(teams[[2, 0, 1]].flip(-1)), logits[[2, 0, 1]])
    torch.testing.assert_close(model.team_logits(teams.expand(2, -1, -1))[0], logits)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    loss = -logits.log_softmax(-1)[1]
    loss.backward()
    assert model.skills.weight.grad[1:7].abs().sum() > 0
    assert model.weight_encoder.readout.weight.grad.abs().sum() > 0
    assert model.skills.weight.grad[7:].abs().sum() == 0
    optimizer.step()
    assert -model.team_logits(teams).log_softmax(-1)[1] < loss


@pytest.mark.parametrize("bad", [[[0], [-1]], [[0], [4]], [[0], [-2]], [[0, 1]]])
def test_reject_invalid_team(bad):
    with pytest.raises(ValueError):
        PIERating(4).team_logits(torch.tensor(bad))
