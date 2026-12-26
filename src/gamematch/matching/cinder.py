# SPDX-License-Identifier: Apache-2.0
"""Cinder's two-stage compatibility test for equally sized, already-formed lobbies."""

from operator import index

import numpy as np


class Cinder:
    """Build bucket and interval profiles for comparing two equally sized lobbies within the
    configured rating range."""
    def __init__(self, low, high, buckets, min_width, *, normal_span=3.0):
        buckets = index(buckets)
        total = high - low
        if (not np.isfinite([low, high, min_width, normal_span]).all() or buckets < 2
                or min_width <= 0 or total < buckets*min_width or normal_span <= 0):
            raise ValueError("invalid bucket geometry")
        # Eq. 3.1. Sample the normal density at equispaced bucket centers.
        x = normal_span * ((2*np.arange(buckets)+1)/buckets - 1)
        inverted = -np.expm1(-0.5*x*x)
        widths = min_width + (total-buckets*min_width) * inverted / inverted.sum()
        self.edges = low + np.cumsum(widths)[:-1]
        self.low, self.high, self.floor = low, high, total / buckets

    def profile(self, ratings):
        """Clip a nonempty finite rating vector to the configured range. Return the lower
        bound, upper bound and sorted bucket indices."""
        values = np.asarray(ratings, dtype=float)
        if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
            raise ValueError("expected a nonempty sequence of finite ratings")
        values = values.clip(self.low, self.high)
        center, width = values.mean(), max(self.floor, values.std())
        return center-width, center+width, np.sort(np.searchsorted(self.edges, values, side="right"))

    @staticmethod
    def compare(a, b, min_overlap=0.0):
        """Return (interval Jaccard, sum of bucket distances). Below min_overlap the
        second element is None."""
        if not 0 <= min_overlap <= 1 or len(a[2]) != len(b[2]):
            raise ValueError("expected equal-sized lobbies and a similarity in [0,1]")
        intersection = max(0., min(a[1], b[1])-max(a[0], b[0]))
        overlap = intersection / (max(a[1], b[1])-min(a[0], b[0]))
        if overlap < min_overlap:
            return overlap, None
        return overlap, int(np.abs(a[2]-b[2]).sum())
