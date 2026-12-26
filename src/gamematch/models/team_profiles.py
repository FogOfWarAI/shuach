# SPDX-License-Identifier: Apache-2.0
"""Match balance from player profiles and a residual-based team-player index."""

from collections import Counter

import numpy as np
import torch
from scipy.stats import rankdata
from torch import nn


def enjoyment_targets(players, telemetry, *, seed=0):
    """Construct the Ghost Recon study's simulated responses (section IV-E).

    Columns contain the eleven positively oriented postgame telemetry statistics.
    These are outcome labels and must be kept apart from pregame predictors.
    """
    players = np.asarray(players)
    values = np.asarray(telemetry, dtype=float)
    if players.ndim != 1 or values.shape != (len(players), 11) or not len(players):
        raise ValueError("expected a player and eleven telemetry values per appearance")
    if not np.isfinite(values).all():
        raise ValueError("telemetry must be finite")
    _, indices = np.unique(players, return_inverse=True)
    rng = np.random.default_rng(seed)
    n = indices.max() + 1
    chosen = np.argsort(rng.random((n, 11)), axis=1)[:, :4]
    weights = rng.random((n, 4))
    weights /= weights.sum(axis=1, keepdims=True)
    percentiles = rankdata(values, axis=0) / (1 + len(players))
    selected = np.take_along_axis(percentiles, chosen[indices], axis=1)
    weighted = selected[:, 0] + ((selected - selected[:, :1]) * weights[indices]).sum(axis=1)
    latent = rankdata(weighted) / (1 + len(players))
    replies = np.where(latent > 0.7, 1.0, np.where(latent < 0.3, 0.0, np.nan))
    return latent, replies


class GhostReconProfiles(nn.Module):
    """BalanceNet match logits and FunNet individual logits with shared profile features."""

    def __init__(self, players, attributes, width=16):
        super().__init__()
        self.embedding = nn.Embedding(players, width, padding_idx=0)
        nn.init.zeros_(self.embedding.weight)
        self.attributes = nn.Linear(attributes, width, bias=False)
        self.balance = nn.Sequential(nn.Linear(2 * width, width), nn.Tanh(), nn.Linear(width, 1))
        self.enjoyment = nn.Sequential(nn.Linear(4 * width, width), nn.Tanh(), nn.Linear(width, 1))

    def forward(self, player_ids, prior_attributes, *, individual=False):
        """Combine player embeddings and prior attributes to produce match balance logits or,
        with individual=True, one enjoyment logit per participant."""
        profiles = self.embedding(player_ids) + self.attributes(prior_attributes)
        teams = profiles.sum(2)
        if not individual:
            return self.balance(teams.flatten(1)).squeeze(-1)
        own = teams.unsqueeze(2).expand_as(profiles)
        other = own.flip(1)
        return self.enjoyment(torch.cat((profiles, own, other, own - profiles), -1)).squeeze(-1)


class TeamPlayerEffect:
    """Average player-specific signed team residuals from a separate reference period."""

    def fit(self, rosters, probabilities, scores):
        """Estimate each player's mean signed residual from aligned rosters, reference
        left-team probabilities and observed left scores. Return self."""
        if len(rosters) != len(probabilities) or len(rosters) != len(scores):
            raise ValueError("misaligned reference matches")
        sums, counts = Counter(), Counter()
        for teams, p, score in zip(rosters, probabilities, scores):
            if not 0 <= p <= 1 or score not in (0, 1):
                raise ValueError("expected a win probability and binary outcome")
            for sign, team in zip((1, -1), teams):
                for player in team:
                    sums[player] += sign * (score - p)
                    counts[player] += 1
        self.effects = {p: sums[p] / n for p, n in counts.items()}
        self.counts = counts
        return self

    def difference(self, teams, min_games=10):
        """Subtract the right team's mean eligible player effect from the left's. Teams with
        no players meeting min_games contribute zero."""
        def average(team):
            kept = [self.effects[p] for p in team if self.counts[p] >= min_games]
            return np.mean(kept) if kept else 0.0

        return average(teams[0]) - average(teams[1])
