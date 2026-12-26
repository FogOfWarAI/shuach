# SPDX-License-Identifier: Apache-2.0
"""Two-view outcome model adapted from KEGC's static hero and dynamic history graphs."""

import torch
from torch import nn
from torch.nn import functional as F


class GraphContrast(nn.Module):
    """Static inputs are row-normalized ally and opposition adjacency matrices.

    History entries have champion, patch, role, side and outcome IDs. Zero role
    masks unused entries. Training additionally takes a per-game balance label.
    """

    def __init__(self, allies, opponents, width=24):
        super().__init__()
        if (
            allies.shape != opponents.shape
            or allies.ndim != 2
            or allies.shape[0] != allies.shape[1]
        ):
            raise ValueError("expected two square adjacency matrices of the same size")
        self.register_buffer("allies", allies)
        self.register_buffer("opponents", opponents)
        self.hero = nn.Embedding(len(allies), width, padding_idx=0)
        self.role = nn.Embedding(6, width, padding_idx=0)
        self.outcome = nn.Embedding(3, width, padding_idx=0)
        self.static = nn.Linear(3 * width, width)
        self.dynamic = nn.Linear(2 * width, width)
        self.posterior = nn.Linear(2 * width, 2 * width)
        self.win = nn.Sequential(nn.Linear(2 * width, width), nn.Tanh(), nn.Linear(width, 1))
        self.balance = nn.Linear(width, 1)

    def forward(self, picks, history):
        """Return win and balance logits, static and dynamic representations, and the latent
        mean and log variance for the draft and its history."""
        w = self.hero.weight
        static_table = self.static(torch.cat((w, self.allies @ w, self.opponents @ w), 1))
        s = static_table[picks]
        hero, role, outcome = history[..., 0], history[..., 2], history[..., 4]
        valid = role != 0
        adjacent = (hero.unsqueeze(-1) == hero.unsqueeze(-2)) | (
            role.unsqueeze(-1) == role.unsqueeze(-2)
        )
        adjacent &= valid.unsqueeze(-1) & valid.unsqueeze(-2)
        edge = adjacent.float()
        edge = edge / edge.sum(-1, keepdim=True).clamp_min(1)
        events = self.hero(hero) + self.role(role) + self.outcome(outcome)
        messages = self.dynamic(torch.cat((events, edge @ events), -1)).tanh()
        d = (valid.unsqueeze(-1) * messages).sum(-2) / valid.sum(-1, keepdim=True).clamp_min(1)
        mu, logvar = self.posterior(torch.cat((s, d), -1)).chunk(2, -1)
        logvar = logvar.clamp(-8, 8)
        z = mu + (torch.randn_like(mu) * (logvar * 0.5).exp() if self.training else 0.0)
        left, right = z.mean(2).unbind(1)
        logit = (
            self.win(torch.cat((left, right), -1)) - self.win(torch.cat((right, left), -1))
        ) / 2
        return logit.squeeze(-1), self.balance((left - right).abs()).squeeze(-1), s, d, mu, logvar

    def loss(self, picks, past, outcomes, balanced):
        """Combine outcome and balance classification errors with contrastive and latent
        regularization terms. Returns one training loss."""
        logits, balance, static, dynamic, mu, logvar = self(picks, past)
        # Match the two representations of each participant against other slots in the game.
        a, b = [F.normalize(x.flatten(1, 2), dim=-1) for x in (static, dynamic)]
        sim = (a @ b.transpose(1, 2)) / 0.2
        labels = torch.arange(sim.shape[1], device=sim.device).repeat(len(sim))
        contrast = (
            F.cross_entropy(sim.flatten(0, 1), labels)
            + F.cross_entropy(sim.transpose(1, 2).flatten(0, 1), labels)
        ) / 2
        kl = 0.5 * (mu.square() + logvar.exp() - logvar - 1).mean()
        return (
            F.binary_cross_entropy_with_logits(logits, outcomes)
            + 0.25 * F.binary_cross_entropy_with_logits(balance, balanced)
            + 0.05 * contrast
            + 0.01 * kl
        )
