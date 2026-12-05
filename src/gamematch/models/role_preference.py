"""Count players assigned to their historically preferred role (Myślak & Deja)."""

from collections import Counter, defaultdict, deque

import numpy as np
from sklearn.linear_model import LogisticRegression


class RolePreference:
    def __init__(self, window=30, minimum=10):
        if not 1 <= minimum <= window:
            raise ValueError("require 1 <= minimum <= window")
        self.minimum = minimum
        self.history = defaultdict(lambda: deque(maxlen=window))
        self.model = LogisticRegression(C=np.inf)

    def observe(self, roster):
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
        self.model.fit(counts, outcomes)
        return self

    def probabilities(self, counts):
        return self.model.predict_proba(counts)[:, 1]
