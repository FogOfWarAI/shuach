# SPDX-License-Identifier: Apache-2.0
"""Outcome-conditioned next-day absence estimates for EOMM-style duel pairing."""

from collections import defaultdict
from math import isfinite

OUTCOMES = ("loss", "draw", "win")


class OutcomeChurn:
    """Smoothed empirical risk given the last two results and a hypothetical result.

    Fit rows of (oldest-first pregame history, observed result, binary absence).
    The global training risk supplies prior pseudo-observations in each state.
    """

    def __init__(self, prior_weight=10.0):
        if not isfinite(prior_weight) or prior_weight <= 0:
            raise ValueError("expected a positive finite prior weight")
        self.prior_weight = prior_weight

    @staticmethod
    def _state(history, outcome):
        state = (*tuple(history)[-2:], outcome)
        if any(s not in OUTCOMES for s in state):
            raise ValueError("invalid duel result")
        return state

    def fit(self, observations):
        """Estimate the absence prior and state counts from (history, result, binary absence
        label) observations. Return self."""
        counts = defaultdict(lambda: [0, 0])
        absent = total = 0
        for history, result, label in observations:
            if label not in (0, 1):
                raise ValueError("absence must be binary")
            bucket = counts[self._state(history, result)]
            bucket[0] += label
            bucket[1] += 1
            absent += label
            total += 1
        if not total:
            raise ValueError("empty training observations")
        self.prior = absent / total
        self.counts = dict(counts)
        return self

    def risk(self, history, result):
        """Return the smoothed probability of absence for a history and proposed result using
        fitted counts."""
        absent, total = self.counts.get(self._state(history, result), (0, 0))
        return (absent + self.prior_weight*self.prior) / (total + self.prior_weight)
