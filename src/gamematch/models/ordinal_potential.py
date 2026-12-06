# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 GameMatch contributors

"""Ordinal potential and cyclic disk decomposition of a partially observed payoff matrix."""

import numpy as np
import torch
from torch import nn


def _network(input_size, hidden, outputs):
    layers = []
    for _ in range(3):
        layers.extend((nn.Linear(input_size, hidden), nn.Tanh()))
        input_size = hidden
    return nn.Sequential(*layers, nn.Linear(hidden, outputs))


class _DiskNetwork(nn.Module):
    def __init__(self, n, cycles, bases, hidden, cyclic_only):
        super().__init__()
        self.cyclic_only = cyclic_only
        self.disk = _network(n, hidden, 2 + 2 * cycles)
        self.basis = _network(1, hidden, bases)

    def forward(self, observations):
        outputs = self.disk(observations).T
        u, v = outputs[0], nn.functional.softplus(outputs[1]) + 1e-5

        def disk(a, b):
            return torch.outer(a, b) - torch.outer(b, a)

        transitive = disk(u, v)
        if self.cyclic_only:
            transitive = torch.zeros_like(transitive)
        cyclic = torch.zeros_like(transitive)
        orthogonal = [] if self.cyclic_only else [nn.functional.normalize(v, dim=0)]
        for c in range(2, len(outputs), 2):
            pair = []
            for vector in outputs[c : c + 2]:
                for axis in orthogonal:
                    vector = vector - torch.dot(vector, axis) * axis
                pair.append(vector)
                orthogonal.append(nn.functional.normalize(vector, dim=0))
            cyclic = cyclic + disk(*pair)
        latent = transitive + cyclic
        # Odd, sign-preserving positive-half maps for each learned basis.
        magnitude = latent.abs().unsqueeze(-1)
        values = torch.sign(latent).unsqueeze(-1) * torch.tanh(
            (self.basis(magnitude) - self.basis(torch.zeros_like(magnitude))).abs()
        )
        return (
            torch.zeros_like(u) if self.cyclic_only else u / v,
            transitive,
            cyclic,
            latent,
            values,
        )


class OrdinalPotential:
    """Fit Vadori & Savani's disk/basis model to an antisymmetric payoff matrix.

    Use NaN on both orientations of unseen pairs. The diagonal must be zero.
    Returns a row-player payoff in [-1,1]. Input observations and losses exclude
    held-out outcomes. The classifier for unseen latent points selects the
    nearest training magnitude and averages basis assignments tied at that point.
    """

    def __init__(
        self,
        cycles=1,
        bases=2,
        hidden=200,
        epochs=500,
        seed=0,
        *,
        cyclic_only=False,
        paper_schedule=False,
    ):
        if cycles < 0 or min(bases, hidden, epochs) < 1:
            raise ValueError("invalid network dimensions or training budget")
        self.cycles, self.bases = cycles, bases
        self.hidden, self.epochs, self.seed = hidden, epochs, seed
        self.cyclic_only, self.paper_schedule = cyclic_only, paper_schedule

    def fit(self, payoffs):
        """Fit the ordinal model to a square payoff matrix, holding out missing entries.
        Store reconstructed scores in payoffs_ and return self."""
        p = torch.tensor(np.asarray(payoffs), dtype=torch.float32)
        if p.ndim != 2 or p.shape[0] != p.shape[1] or p.shape[0] < 2 * self.cycles + 1:
            raise ValueError("expected square payoff matrix large enough for the disk rank")
        if (
            not torch.allclose(p, -p.T, equal_nan=True)
            or not (p.diag() == 0).all()
            or (p.abs() > 1).any()
        ):
            raise ValueError("expected antisymmetric payoffs in [-1,1] with zero diagonal")
        observed = p.isfinite() & ~torch.eye(len(p), dtype=torch.bool)
        if not observed.any():
            raise ValueError("at least one pair must be observed")
        # The row features contain only observed training entries.
        inputs = p.nan_to_num()
        target = p[observed]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            model = _DiskNetwork(len(p), self.cycles, self.bases, self.hidden, self.cyclic_only)
            if self.paper_schedule:
                for layer in model.modules():
                    if isinstance(layer, nn.Linear):
                        nn.init.xavier_uniform_(layer.weight)
                        nn.init.zeros_(layer.bias)
            optimizer = torch.optim.Adam(
                model.parameters(), lr=1e-4 if self.paper_schedule else 0.001
            )
            for epoch in range(self.epochs):
                if self.paper_schedule and epoch == 2000:
                    optimizer.param_groups[0]["lr"] = 5e-6
                _, t, c, d, candidates = model(inputs)
                basis = candidates[observed]
                errors = (basis - target[:, None]).square()
                reconstruction = errors.min(dim=1).values.mean() / 4
                denom = (d[observed].abs().mean() * target.abs().mean()).clamp_min(1e-8)

                def sign_loss(component):
                    x = component[observed]
                    mismatch = (-x * target).clamp_min(0) + x.square() * (target == 0)
                    return mismatch.mean() / denom

                perm = torch.randperm(len(target))
                delta = (d[observed] - d[observed][perm])[:, None] * (basis - basis[perm])
                monotonicity = (-delta).clamp_min(0).mean() / delta.abs().mean().clamp_min(1e-8)
                loss = (
                    reconstruction + 1000 * sign_loss(t) + 10 * sign_loss(c) + 1000 * monotonicity
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        with torch.no_grad():
            potential, _, _, latent, basis_maps = model(inputs)
            nearest = (basis_maps[observed] - target[:, None]).abs().argmin(dim=1)
            self.ratings_ = potential.numpy().copy()
            # Only the training assignments are used for the function selector.
            magnitudes, idx = np.unique(latent[observed].abs().numpy(), return_inverse=True)
            votes = np.zeros((len(magnitudes), self.bases))
            np.add.at(votes, (idx, nearest.numpy()), 1)
            weights = votes / votes.sum(axis=1, keepdims=True)
            query = latent.abs().numpy()
            right = np.searchsorted(magnitudes, query).clip(0, len(magnitudes) - 1)
            left = (right - 1).clip(0)
            closer = np.where(
                abs(query - magnitudes[left]) <= abs(query - magnitudes[right]), left, right
            )
            self.payoffs_ = (basis_maps.numpy() * weights[closer]).sum(axis=-1)
        return self
