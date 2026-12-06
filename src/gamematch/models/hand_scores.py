# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 GameMatch contributors

"""Benchmarked score updates for luck-based hidden-information duels (2025)."""

import math

from scipy.special import expit


class HandScoreRating:
    """Update from lower-is-better starting and final hand scores.

    benchmark_share estimates the left share of combined final points. The
    preprint's text and selected beta have opposite signs; callers must give beta
    explicitly for their hand-score convention. Equal sensitivity for both sides
    keeps updates zero sum as in the paper's experiment.
    """

    def __init__(self, *, beta, alpha=-math.log10(40) / 500, sensitivity=0.625):
        if (
            not all(map(math.isfinite, (alpha, beta, sensitivity)))
            or alpha >= 0
            or sensitivity <= 0
        ):
            raise ValueError("invalid rating coefficients")
        self.alpha, self.beta, self.k = alpha, beta, sensitivity
        self.ratings = {}

    def benchmark_share(self, a, b, hand_a, hand_b):
        """Estimate a's share of the final points using the current rating difference and the
        two nonnegative hand scores."""
        if a == b or not all(map(math.isfinite, (hand_a, hand_b))) or min(hand_a, hand_b) < 0:
            raise ValueError("expected distinct players and nonnegative finite hand scores")
        difference = self.ratings.get(a, 1000.0) - self.ratings.get(b, 1000.0)
        return float(
            expit(math.log(10) * (self.alpha * difference + self.beta * (hand_a - hand_b)))
        )

    def update(self, a, b, hand_a, hand_b, final_a, final_b):
        """Update both player ratings from hand and final scores using the model's sign-gated
        residual rule."""
        if not all(map(math.isfinite, (final_a, final_b))) or min(final_a, final_b) < 0:
            raise ValueError("invalid final score")
        share = self.benchmark_share(a, b, hand_a, hand_b)
        residual = final_a - share * (final_a + final_b)
        # Winners cannot lose rating and losers cannot gain rating.
        change = -self.k * residual if residual * (final_b - final_a) <= 0 else 0.0
        self.ratings[a] = self.ratings.get(a, 1000.0) + change
        self.ratings[b] = self.ratings.get(b, 1000.0) - change
