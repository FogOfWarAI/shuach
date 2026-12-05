"""Match balance from player profiles and a residual-based team-player index."""

from collections import Counter

import numpy as np
import torch
from torch import nn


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
        def average(team):
            kept = [self.effects[p] for p in team if self.counts[p] >= min_games]
            return np.mean(kept) if kept else 0.0

        return average(teams[0]) - average(teams[1])
