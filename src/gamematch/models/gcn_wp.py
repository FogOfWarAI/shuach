# SPDX-License-Identifier: Apache-2.0
"""GCN-WP team-fixture graph with chronological, observable neighborhoods."""

import numpy as np
from torch import nn


class TeamGameGraph:
    """Append two team nodes per completed game, connected to opponents and last games."""

    def __init__(self, width):
        if not isinstance(width, int) or width < 1:
            raise ValueError("expected a positive feature width")
        self.width = width
        self.features, self.edges, self.latest = [], [], {}

    def append(self, teams, delta):
        """Append one completed game with two distinct team IDs and a finite
        feature-difference vector of the configured width."""
        left, right = teams
        delta = np.asarray(delta, dtype=float)
        if left == right or delta.shape != (self.width,) or not np.isfinite(delta).all():
            raise ValueError("expected distinct teams and a finite feature-difference vector")
        n = len(self.features)
        self.features.extend((delta.copy(), -delta))
        self.edges.extend(([n + 1], [n]))
        for node, team in zip((n, n + 1), teams):
            if team in self.latest:
                prev = self.latest[team]
                self.edges[node].append(prev)
                self.edges[prev].append(node)
            self.latest[team] = node

    def _neighbors(self, i, *, loops):
        edges = [*self.edges[i], i] if loops else self.edges[i]
        norm = len(edges)
        return [(j, 1 / np.sqrt(norm * (len(self.edges[j]) + int(loops)))) for j in edges]

    def team_inputs(self, team):
        """Return raw, normalized GCN and order-one/two Chebyshev filter inputs."""
        if team not in self.latest:
            return np.zeros((4, self.width))
        i = self.latest[team]
        root = self.features[i]
        gcn = sum(w * self.features[j] for j, w in self._neighbors(i, loops=True))
        one = np.zeros(self.width)
        two = np.zeros(self.width)
        for j, w in self._neighbors(i, loops=False):
            one -= w * self.features[j]
            for k, v in self._neighbors(j, loops=False):
                two += w * v * self.features[k]
        return np.array([root, gcn, one, 2 * two - root])


class TeamGraphPredictor(nn.Module):
    """One graph convolution on each team's latest completed node, then a shared readout."""

    def __init__(self, width, mode="gcn", hidden=32):
        super().__init__()
        options = {"raw": (0,), "gcn": (1,), "chebyshev": (0, 2, 3)}
        self.basis = options[mode]
        self.head = nn.Sequential(
            nn.Linear(width * len(self.basis), hidden), nn.ReLU(), nn.Linear(hidden, 1, bias=False)
        )

    def forward(self, sides):
        """Select the configured graph basis features from both sides and return the
        difference of their learned scores."""
        inputs = sides[:, :, self.basis, :].flatten(2)
        scores = self.head(inputs).squeeze(-1)
        return scores[:, 0] - scores[:, 1]
