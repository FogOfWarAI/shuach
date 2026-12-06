# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 GameMatch contributors

"""Directed co-play graph and teammate autoencoder of Sapienza, Goyal and Ferrara."""

from collections import Counter, defaultdict
from math import exp

import numpy as np
import torch
from torch import nn


class PerformanceNetwork:
    """Sum player-specific performance deltas on short- and long-term teammate links."""

    def __init__(self):
        self._clock = Counter()
        self._recent = defaultdict(dict)
        self.meetings = Counter()
        self.short = Counter()
        self.long = Counter()

    def observe(self, team, deltas):
        """Add one completed team's per-player deltas to the directed short- and long-term
        teammate histories."""
        if len(team) < 2 or len(set(team)) != len(team) or len(team) != len(deltas):
            raise ValueError("expected distinct teammates and one delta per player")
        if not np.isfinite(deltas).all():
            raise ValueError("performance deltas must be finite")
        for p, delta in zip(team, deltas):
            period = self._clock[p]
            for mate in team:
                if mate != p:
                    self.meetings[p, mate] += 1
                    self.short[p, mate] += delta
                    self._recent[p][mate] = period
            for mate, last in self._recent[p].items():
                self.long[p, mate] += exp(last - period) * delta
            self._clock[p] += 1


class TeammateAutoencoder:
    """Reconstruct directed performance deltas with loss only on observed edges."""

    def fit(self, weights, *, dimension=16, width=64, epochs=200, seed=0):
        """Train a masked reconstruction model on a square directed weight matrix and store
        the rescaled reconstruction in weights_. Return self."""
        data = np.asarray(weights, dtype=np.float32)
        if (
            data.ndim != 2
            or data.shape[0] != data.shape[1]
            or np.isinf(data).any()
            or not np.isfinite(data).any()
            or min(epochs, width, dimension) < 1
        ):
            raise ValueError("expected square directed network with observed finite weights")
        mask = torch.tensor(np.isfinite(data))
        x = torch.tensor(np.nan_to_num(data))
        # Scale the target using only known edges. Keep missing entries at zero.
        scale = max(float(x[mask].square().mean().sqrt()), 1e-8)
        x = x / scale
        n = len(x)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(
                nn.Linear(n, width),
                nn.ReLU(),
                nn.Linear(width, dimension),
                nn.ReLU(),
                nn.Linear(dimension, width),
                nn.ReLU(),
                nn.Linear(width, n),
            )
            optimizer = torch.optim.Adam(net.parameters(), lr=0.002)
            for _ in range(epochs):
                loss = (net(x)[mask] - x[mask]).square().mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            self.weights_ = net(x).detach().numpy() * scale
        return self

    def recommend(self, player, candidates):
        """Rank candidate node indices by predicted skill gain for this player."""
        return sorted(
            (i for i in candidates if i != player),
            key=lambda i: self.weights_[player, i],
            reverse=True,
        )
