# SPDX-License-Identifier: Apache-2.0
import numpy as np
import torch

from gamematch.models.gcn_wp import TeamGameGraph, TeamGraphPredictor
from gamematch.models.uncertainty import UncertainClassifier


def test_chronological_graph_features_and_antisymmetry():
    g = TeamGameGraph(2)
    assert not g.team_inputs("a").any()
    g.append(("a", "b"), [2, -1])
    a, b = g.team_inputs("a"), g.team_inputs("b")
    np.testing.assert_allclose(a[1], 0)
    np.testing.assert_allclose(a, -b)
    g.append(("b", "c"), [3, 1])
    g.append(("a", "d"), [-1, -2])
    x = torch.tensor(
        [[g.team_inputs("a").tolist(), g.team_inputs("c").tolist()]], dtype=torch.float32
    )
    for mode in ("raw", "gcn", "chebyshev"):
        m = TeamGraphPredictor(2, mode)
        torch.testing.assert_close(m(x), -m(x.flip(1)))


def test_du_loss_integrates_probabilities_and_backpropagates_scale():
    torch.manual_seed(0)
    m = UncertainClassifier(2)
    x = torch.rand(3, 2)
    h = m.encoder(x)
    mu, sigma = m.mean(h), m.log_scale(h).exp()
    noise = torch.randn(10, 3, 2)
    logp = m(x, noise=noise)
    expected = (mu + sigma * noise).softmax(-1).mean(0)
    torch.testing.assert_close(logp.exp(), expected)
    (-logp[:, 1].mean()).backward()
    assert torch.isfinite(m.log_scale.weight.grad).all()
    assert m.log_scale.weight.grad.abs().sum() > 0
