# SPDX-License-Identifier: Apache-2.0
"""Gu et al.'s MassNE for two armies represented by integer unit counts (WWW 2023)."""

import torch
from torch import nn
from torch.nn import functional as F


def pair_network(width: int) -> nn.Sequential:
    """Construct the small neural scorer used by MassNE to map a game-unit feature vector of
    the supplied width to a nonnegative scalar."""
    layers = nn.Sequential(
        nn.Linear(width, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1), nn.ReLU()
    )
    # Keep pairs active at initialization even for narrow embeddings.
    nn.init.constant_(layers[-2].bias, 0.25)
    return layers


class MassNE(nn.Module):
    """Predict the winning log odds via individual, cooperation and suppression scores.

    The four nonnegative utility tables have separate rows per unit type. Their
    zero-count utilities are fixed at zero. Use monotonicity_loss in training.
    """

    def __init__(self, n_units: int, max_count: int = 799, width: int = 10):
        super().__init__()
        if n_units < 2 or min(max_count, width) < 1:
            raise ValueError("expected at least two unit types and positive count/width")
        self.utilities = nn.Parameter(torch.full((4, n_units, max_count), 0.5))
        self.individual = nn.Parameter(torch.zeros(n_units))
        self.cooperator = nn.Parameter(torch.randn(n_units, width))
        self.attacker = nn.Parameter(torch.randn(n_units, width))
        self.defender = nn.Parameter(torch.randn(n_units, width))
        self.cooperation = pair_network(width)
        self.suppression = pair_network(width)
        self.register_buffer("types", torch.arange(n_units))
        self.register_buffer("distinct", ~torch.eye(n_units, dtype=torch.bool))

    def monotonicity_loss(self) -> torch.Tensor:
        """One-sided adjacent-count hinge, with fixed lower neighbor as in author code."""
        utility = F.relu(self.utilities)
        return F.relu(utility[..., :-1].detach() - utility[..., 1:]).sum()

    def forward(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        """Score two game rosters given equally shaped (batch, unit types) count tensors.
        Return one signed composition score per match."""
        if left.ndim != 2 or left.shape != right.shape or left.shape[1] != len(self.types):
            raise ValueError("expected a common (batch, n_units) shape")
        if left.dtype != torch.long or right.dtype != torch.long:
            raise ValueError("expected integer counts of dtype torch.long")
        counts = torch.cat((left, right))
        if torch.any(counts < 0) or torch.any(counts > self.utilities.shape[-1]):
            raise ValueError("unit count outside fitted table")
        table = F.pad(F.relu(self.utilities), (1, 0))
        individual, coop, attack, defend = table[:, self.types, counts].unbind(0)
        pair = self.cooperation(self.cooperator[:, None] * self.cooperator[None]).squeeze(-1)
        counter = self.suppression(self.attacker[:, None] * self.defender[None]).squeeze(-1)
        same_side = individual @ F.softplus(self.individual) + (
            (coop @ (pair * self.distinct)) * coop
        ).sum(-1)
        sa, sb = same_side.chunk(2)
        attack_a, attack_b = (attack @ counter).chunk(2)
        defend_a, defend_b = defend.chunk(2)
        return sa - sb + (attack_a * defend_b - attack_b * defend_a).sum(-1)
