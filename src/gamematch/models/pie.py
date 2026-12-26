# SPDX-License-Identifier: Apache-2.0
"""PIE player and team evaluation from Yan et al. (IEEE CoG 2025), Eqs. 1–8."""

import math

import torch
from torch import nn


class _SetBlock(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.qkv = nn.Linear(dimension, 3 * dimension)
        self.attention_norm = nn.LayerNorm(dimension)
        self.ff = nn.Sequential(
            nn.Linear(dimension, 2 * dimension), nn.ReLU(), nn.Linear(2 * dimension, dimension)
        )
        self.ff_norm = nn.LayerNorm(dimension)

    def forward(self, x, present):
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(x.size(-1))
        scores = scores.masked_fill(~present.unsqueeze(-2), -torch.inf)
        x = self.attention_norm(x + scores.softmax(dim=-1) @ v)
        return self.ff_norm(x + self.ff(x))


class _SetEncoder(nn.Module):
    def __init__(self, dimension, layers):
        super().__init__()
        self.blocks = nn.ModuleList(_SetBlock(dimension) for _ in range(layers))
        self.readout = nn.Linear(dimension, 1)

    def forward(self, x, present):
        for block in self.blocks:
            x = block(x, present)
        return self.readout(x).squeeze(-1)


class PIERating(nn.Module):
    """Learn a table of player skill vectors and contextual scalar ratings.

    Use the neural extra. Player IDs are integer indices in [0, num_players);
    -1 pads unequal rosters. Allocate IDs before constructing the model.
    Player and team protocols are fitted separately in the paper.
    """

    def __init__(self, num_players, dimension=8, layers=1):
        super().__init__()
        if num_players < 1 or dimension < 2 or layers < 1:
            raise ValueError("need players, dimension >= 2, and at least one attention block")
        self.skills = nn.Embedding(num_players + 1, dimension, padding_idx=0)
        self.rating_encoder = _SetEncoder(dimension, layers)
        self.weight_encoder = _SetEncoder(dimension, layers)

    def _inputs(self, ids):
        present = ids != -1
        if ids.dtype != torch.long or ids.ndim < 1:
            raise ValueError("expected an integer (torch.long) player ID tensor")
        if ids.shape[-1] == 0 or not present.any(dim=-1).all():
            raise ValueError("each roster must contain at least one player")
        if (ids < -1).any() or (ids >= self.skills.num_embeddings - 1).any():
            raise ValueError("player ID outside the embedding table")
        return self.skills(ids + 1), present

    def player_logits(self, ids):
        """Eq. 4. Score competing individuals in the last axis, including optional batches.

        Padded slots receive negative infinity. Apply softmax along the last axis
        for win probabilities, or pass the logits to cross entropy for training.
        """
        x, present = self._inputs(ids)
        if (present.sum(dim=-1) < 2).any():
            raise ValueError("a match needs at least two competing players")
        return self.rating_encoder(x, present).masked_fill(~present, -torch.inf)

    def team_components(self, ids):
        """Eqs. 5–6. Return individual ratings and sigmoid weights, zero at padded slots.

        Inputs have shape (..., teams, slots). Attention operates within each team.
        """
        if ids.ndim < 2 or ids.size(-2) < 2:
            raise ValueError("a team match needs at least two teams")
        x, present = self._inputs(ids)
        ratings = self.rating_encoder(x, present)
        weights = self.weight_encoder(x, present).sigmoid()
        return ratings.masked_fill(~present, 0), weights.masked_fill(~present, 0)

    def team_logits(self, ids):
        """Eq. 7. Sum weighted individual ratings, returning (..., teams) winner logits."""
        ratings, weights = self.team_components(ids)
        return (ratings * weights).sum(dim=-1)

    def forward(self, ids, *, teams=False):
        """Return player logits by default, or team logits for roster input with teams=True."""
        return self.team_logits(ids) if teams else self.player_logits(ids)
