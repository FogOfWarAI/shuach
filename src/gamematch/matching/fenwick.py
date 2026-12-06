# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 GameMatch contributors

"""A bounded integer-rating queue index with Fenwick bucket counts (Fekete, 2026)."""

import math
from numbers import Integral

import numpy as np


def _integer(value):
    if not isinstance(value, Integral) or isinstance(value, bool):
        raise ValueError("expected an integer")
    return int(value)


def bucket_gap_risk(bucket_distance, width, tolerance):
    """Chance that two continuous uniform within-bucket ratings differ by more than tolerance."""
    j, b = _integer(bucket_distance), _integer(width)
    if j < 0 or b < 1 or not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("expected nonnegative distance and tolerance, and positive width")
    if j == 0:
        return max(0.0, 1 - tolerance / b) ** 2
    offset = tolerance / b - j
    if offset >= 0:
        return 0.5 * max(0.0, 1 - offset) ** 2
    return 1 - 0.5 * max(0.0, 1 + offset) ** 2


def empirical_bucket_gap_risk(bucket_distance, width, tolerance, histogram):
    """Conditional gap risk for two independent draws from an integer rating histogram."""
    j, b = _integer(bucket_distance), _integer(width)
    counts = np.asarray(histogram, dtype=float)
    if (
        j < 0
        or b < 1
        or not math.isfinite(tolerance)
        or tolerance < 0
        or counts.ndim != 1
        or not np.isfinite(counts).all()
        or np.any(counts < 0)
    ):
        raise ValueError("invalid histogram or bucket parameters")
    ratings = np.arange(len(counts))
    start = np.minimum((ratings // b + j) * b, len(counts))
    stop = np.minimum(start + b, len(counts))
    cumulative = np.r_[0.0, np.cumsum(counts)]
    mass = counts @ (cumulative[stop] - cumulative[start])
    if mass <= 0:
        raise ValueError("no observed rating mass at this bucket distance")
    radius = min(math.floor(tolerance), len(counts))
    low = np.clip(ratings - radius, start, stop)
    high = np.clip(ratings + radius + 1, start, stop)
    within = counts @ (cumulative[high] - cumulative[low])
    return float(np.clip(1 - within / mass, 0, 1))


class FenwickQueue:
    """Dynamic rank, range and nearest-player queries, with stable insertion-order ties.

    Bucket counts fit in O(B) space; waiting tickets take O(N) space. Exact queries
    filter boundary buckets on the stored original ratings. Mutations cost O(log B).
    """

    def __init__(self, minimum=0, maximum=4000, bucket_width=25):
        self.minimum, self.maximum, self.width = map(_integer, (minimum, maximum, bucket_width))
        if self.minimum > self.maximum or self.width < 1:
            raise ValueError("invalid rating domain or bucket width")
        n = (self.maximum - self.minimum) // self.width + 1
        self._counts = [0] * (n + 1)
        self._buckets = [{} for _ in range(n)]
        self._ticket = {}
        self._sequence = 0

    def __len__(self):
        return len(self._ticket)

    def _bucket(self, rating):
        return (rating - self.minimum) // self.width

    def _change(self, bucket, delta):
        i = bucket + 1
        while i < len(self._counts):
            self._counts[i] += delta
            i += i & -i

    def _prefix(self, stop):
        total = 0
        while stop:
            total += self._counts[stop]
            stop -= stop & -stop
        return total

    def _select(self, rank):
        """Return the bucket containing a zero-based valid order statistic."""
        index = 0
        step = 1 << (len(self._buckets).bit_length() - 1)
        while step:
            nxt = index + step
            if nxt < len(self._counts) and self._counts[nxt] <= rank:
                index = nxt
                rank -= self._counts[nxt]
            step //= 2
        return index

    def add(self, player, rating):
        """Insert a new player ticket with an integer rating inside the index range,
        preserving insertion order for tied candidates."""
        rating = _integer(rating)
        if player in self._ticket or not self.minimum <= rating <= self.maximum:
            raise ValueError("expected a new ticket with a rating in the index domain")
        b = self._bucket(rating)
        self._buckets[b][player] = (rating, self._sequence)
        self._ticket[player] = b
        self._sequence += 1
        self._change(b, 1)

    def remove(self, player):
        """Remove the named ticket and decrement its bucket count. An unknown player raises
        KeyError."""
        b = self._ticket.pop(player)
        del self._buckets[b][player]
        self._change(b, -1)

    def rank(self, rating):
        """Count waiting players strictly below an exact rating."""
        rating = _integer(rating)
        if rating <= self.minimum:
            return 0
        if rating > self.maximum:
            return len(self)
        b = self._bucket(rating)
        return self._prefix(b) + sum(r < rating for r, _ in self._buckets[b].values())

    def count(self, low, high, *, exact=True):
        """Count the closed interval, or all intersecting buckets when exact=False."""
        low, high = max(self.minimum, _integer(low)), min(self.maximum, _integer(high))
        if low > high:
            return 0
        if exact:
            return self.rank(high + 1) - self.rank(low)
        return self._prefix(self._bucket(high) + 1) - self._prefix(self._bucket(low))

    def nearest(self, rating, k):
        """Find k nearest original ratings, jumping over unoccupied buckets."""
        rating, k = _integer(rating), _integer(k)
        if k < 0:
            raise ValueError("k must be nonnegative")
        if not k or not self:
            return []
        b = self._bucket(min(self.maximum, max(self.minimum, rating)))
        left = self._prefix(b) - 1
        right = left + 1
        candidates = []
        while left >= 0 or right < len(self):
            lo = self._select(left) if left >= 0 else None
            hi = self._select(right) if right < len(self) else None
            lo_dist = (
                rating - (self.minimum + (lo + 1) * self.width - 1)
                if lo is not None
                else float("inf")
            )
            hi_dist = (
                max(0, self.minimum + hi * self.width - rating) if hi is not None else float("inf")
            )
            if len(candidates) == k and min(lo_dist, hi_dist) > candidates[-1][0]:
                break
            if lo_dist <= hi_dist:
                chosen = lo
                left -= len(self._buckets[lo])
            else:
                chosen = hi
                right += len(self._buckets[hi])
            candidates.extend(
                (abs(r - rating), seq, p) for p, (r, seq) in self._buckets[chosen].items()
            )
            candidates.sort()
            del candidates[k:]
        return [p for _, _, p in candidates]
