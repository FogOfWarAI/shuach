# SPDX-License-Identifier: Apache-2.0
"""Post-draft composition scoring using bilinear avatar effects or quantized counters."""

import torch
from torch import nn
from torch.nn import functional as F


def _network(input_width, hidden, depth, output):
    layers = []
    for _ in range(depth):
        layers.extend((nn.Linear(input_width, hidden), nn.LeakyReLU(0.01)))
        input_width = hidden
    layers.append(nn.Linear(input_width, output))
    network = nn.Sequential(*layers)
    for layer in network:
        if isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
    return network


class GameAvatarEmbedding(nn.Module):
    """Learn directional synergy and opposition as bilinear forms (equations 1–3)."""

    def __init__(self, vocab, width=16):
        super().__init__()
        self.avatar = nn.Embedding(vocab, width, padding_idx=0)
        self.bias = nn.Embedding(vocab, 1, padding_idx=0)
        self.synergy = nn.Parameter(torch.empty(width, width))
        self.opposition = nn.Parameter(torch.empty(width, width))
        nn.init.normal_(self.avatar.weight, std=0.05)
        with torch.no_grad():
            self.avatar.weight[0].zero_()
        nn.init.zeros_(self.bias.weight)
        nn.init.xavier_uniform_(self.synergy)
        nn.init.xavier_uniform_(self.opposition)

    def forward(self, rosters):
        """Score indexed two-team avatar rosters with individual, within-team and
        opposing-team embedding terms. Return one left-side logit per match."""
        members = self.avatar(rosters)
        total = members.sum(2)
        all_pairs = ((total @ self.synergy) * total).sum(-1)
        self_pairs = ((members @ self.synergy) * members).sum((-1, -2))
        local = self.bias(rosters).sum((2, 3)) + all_pairs - self_pairs
        cross = (total[:, 0] @ (self.opposition - self.opposition.T)) * total[:, 1]
        return local[:, 0] - local[:, 1] + cross.sum(-1)


class NeuralRatingTable(nn.Module):
    """A shared log-strength network on team compositions (NRT)."""

    def __init__(self, vocab, hidden=128):
        super().__init__()
        self.vocab = vocab
        self.strength = _network(vocab, hidden, 4, 1)

    def forward(self, rosters):
        """Return the left-minus-right learned strength of two rosters from their count
        vectors."""
        values = _counts(rosters, self.vocab)
        scores = self.strength(values).squeeze(-1)
        return scores[:, 0] - scores[:, 1]


def _counts(rosters, vocab):
    counts = torch.zeros((*rosters.shape[:2], vocab), device=rosters.device)
    counts.scatter_add_(2, rosters, torch.ones_like(rosters, dtype=counts.dtype))
    counts[:, :, 0] = 0
    return counts


class NeuralCounterTable(nn.Module):
    """Vector-quantized antisymmetric NCT residual for a frozen NRT probability."""

    def __init__(self, vocab, hidden=128, categories=27):
        super().__init__()
        self.vocab = vocab
        self.encoder = _network(vocab, hidden, 2, hidden)
        self.codebook = nn.Embedding(categories, hidden)
        nn.init.trunc_normal_(self.codebook.weight, std=0.02)
        self.decoder = _network(2 * hidden, hidden, 4, 1)

    def components(self, rosters):
        """Return the signed matchup residual, continuous team embeddings and corresponding
        nearest codebook vectors."""
        latent = self.encoder(_counts(rosters, self.vocab))
        indices = torch.cdist(latent, self.codebook.weight).argmin(-1)
        entry = self.codebook(indices)
        left, right = (latent + (entry - latent).detach()).unbind(1)
        forward = self.decoder(torch.cat((left, right), -1)).tanh()
        reverse = self.decoder(torch.cat((right, left), -1)).tanh()
        return ((forward - reverse) / 2).squeeze(-1), latent, entry

    def forward(self, rosters):
        """Return one antisymmetric matchup residual per roster pair for combination with the
        base estimate."""
        return self.components(rosters)[0]

    def loss(self, rosters, outcome, base):
        """Compute residual outcome error and codebook losses from the rosters, observed
        outcomes and detached base predictions."""
        residual, latent, entry = self.components(rosters)
        mean = self.codebook.weight.mean(0).expand_as(latent)
        return (
            F.mse_loss(residual, outcome - base.detach())
            + F.mse_loss(entry, latent.detach())
            + 0.01 * F.mse_loss(latent, entry.detach())
            + 0.25 * F.mse_loss(mean, latent.detach())
        )
