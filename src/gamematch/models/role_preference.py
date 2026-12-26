# SPDX-License-Identifier: Apache-2.0
"""Count players assigned to their historically preferred role (Myślak & Deja)."""

from collections import Counter, defaultdict, deque

import numpy as np
from sklearn.linear_model import LogisticRegression


class RolePreference:
    """Estimate a binary outcome from counts of historically preferred roles, using a bounded
    role history per player."""
    def __init__(self, window=30, minimum=10):
        if not 1 <= minimum <= window:
            raise ValueError("require 1 <= minimum <= window")
        self.minimum = minimum
        self.history = defaultdict(lambda: deque(maxlen=window))
        self.model = LogisticRegression(C=np.inf)

    def observe(self, roster):
        """Append (player, role) assignments from an observed roster to the players' rolling
        histories."""
        for player, role in roster:
            self.history[player].append(role)

    def count(self, roster):
        """Count uniquely preferred assignments, or return None for insufficient history."""
        total = 0
        for player, role in roster:
            history = self.history.get(player, ())
            if len(history) < self.minimum:
                return None
            counts = Counter(history)
            total += (
                counts[role] == max(counts.values())
                and list(counts.values()).count(counts[role]) == 1
            )
        return total

    def fit(self, counts, outcomes):
        """Fit logistic regression on a two-dimensional matrix of role-count features and
        aligned binary outcome labels. Return self."""
        self.model.fit(counts, outcomes)
        return self

    def probabilities(self, counts):
        """Return fitted positive-class probabilities for rows of role-count features in
        input order."""
        return self.model.predict_proba(counts)[:, 1]
