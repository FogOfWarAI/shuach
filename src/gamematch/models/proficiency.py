# SPDX-License-Identifier: Apache-2.0
"""Assignment-conditioned player histories and cross-team role interactions."""

import torch
from torch import nn


class ProficiencyCongruency(nn.Module):
    """Two-stage composition Transformer. Current slots have fixed role order.

    current [B,2,R,2] contains champion and patch IDs. history [B,2,R,L,5]
    contains champion, patch, historical role, side and outcome. Zero represents
    padding in the history role field. Role/side/outcome IDs start at one.
    """

    def __init__(self, champions, patches, roles=5, length=8, width=32):
        super().__init__()
        self.tables = nn.ModuleList(
            nn.Embedding(size, width, padding_idx=0)
            for size in (champions, patches, roles + 1, 3, 3)
        )
        self.side = nn.Embedding(2, width)
        self.position = nn.Embedding(length, width)
        self.query = nn.Parameter(torch.zeros(width))
        self.token = nn.Parameter(torch.zeros(width))
        self.event_norm, self.player_norm = nn.LayerNorm(width), nn.LayerNorm(width)
        self.pair = nn.Sequential(
            nn.Linear(4 * width, width), nn.GELU(), nn.Linear(width, width), nn.LayerNorm(width)
        )
        self.history = nn.TransformerEncoderLayer(
            width, 2, 2 * width, dropout=0.0, batch_first=True
        )
        self.composition = nn.TransformerEncoderLayer(
            width, 2, 2 * width, dropout=0.0, batch_first=True
        )
        self.readout = nn.Linear(width, 1)

    def _summary(self, current, past):
        b, sides, roles, length, _ = past.shape
        positions = torch.arange(length, device=past.device)
        role_ids = torch.arange(1, roles + 1, device=past.device)
        assigned = (
            self.tables[0](current[..., 0])
            + self.tables[1](current[..., 1])
            + self.tables[2](role_ids)
        )
        events = sum(table(past[..., i]) for i, table in enumerate(self.tables))
        events = self.event_norm(events) + self.position(positions)
        sequence = torch.cat(((assigned + self.query).unsqueeze(-2), events), dim=-2)
        pad = past[..., 2] == 0
        mask = torch.cat((torch.zeros_like(pad[..., :1]), pad), dim=-1)
        summary = self.history(sequence.flatten(0, 2), src_key_padding_mask=mask.flatten(0, 2))
        return summary[:, 0].reshape(b, sides, roles, -1) + assigned

    def _score(self, summary):
        sides = torch.arange(2, device=summary.device)
        p = self.player_norm(summary + self.side(sides)[None, :, None, :])
        a, b = p.unbind(1)
        pairs = self.pair(torch.cat((a, b, a - b, a * b), -1))
        role_ids = torch.arange(1, a.shape[1] + 1, device=p.device)
        tokens = torch.cat(
            (self.token.expand(len(p), 1, -1), a, b, pairs + self.tables[2](role_ids)), dim=1
        )
        return self.readout(self.composition(tokens)[:, 0]).squeeze(-1)

    def forward(self, current, past):
        """Combine current champion/patch IDs and masked role histories into one signed
        matchup logit per batch row."""
        summary = self._summary(current, past)
        return (self._score(summary) - self._score(summary.flip(1))) / 2
