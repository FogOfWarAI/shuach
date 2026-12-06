# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 GameMatch contributors

"""Placement ratings for free-for-all contests, including ties across any number of players."""

from itertools import groupby
from math import isfinite

import numpy as np
from scipy.special import softmax


class RaceElo:
    """Powell's speed-Elo or endure-Elo on strict finish orders (equations 46–50).

    A fixed k=0.36 follows the paper's Formula 1 experiment. The entire
    likelihood gradient uses pre-race log strengths.
    """

    def __init__(self, mode="endure", k=0.36):
        if mode not in {"speed", "endure"} or not isfinite(k) or k <= 0:
            raise ValueError("expected speed or endure with positive finite k")
        self.ratings = {}
        self.mode, self.k = mode, k

    def skills(self, players):
        """Return current ratings in the given player order, using zero for previously unseen
        players."""
        return [self.ratings.get(player, 0.0) for player in players]

    def update(self, placements, time_seconds=None):
        """Update ratings in place from a mapping of contestants to distinct finite
        placements for one race."""
        places = list(placements.values())
        if len(places) < 2 or not np.isfinite(places).all() or len(set(places)) != len(places):
            raise ValueError("expected a strict order with at least two competitors")
        reverse = self.mode == "endure"
        order = sorted(placements, key=placements.__getitem__, reverse=reverse)
        strengths = np.array(self.skills(order))
        direction = -1 if reverse else 1
        gradient = np.zeros(len(order))
        for first in range(len(order) - 1):
            gradient[first] += 1
            gradient[first:] -= softmax(direction * strengths[first:])
        self.ratings.update(zip(order, strengths + direction * self.k * gradient))


class PlacementRating:
    """Use the upstream multi-skill rating systems exposed by Elo-MMR-Py.

    Each update supplies string player IDs and lower-is-better finishing positions.
    Equally placed players form one tie group. Time uses seconds since Unix epoch.
    Optional backend (CPython 3.11+) is imported only when an instance is created.
    """

    def __init__(self, system="mmr"):
        from elo_mmr_py import Rater

        self._rater = Rater(system=system)

    def skills(self, players):
        """Return current unrounded means, including the population prior for unseen IDs."""
        ratings = self._rater.ratings
        return [
            ratings[player].mu if player in ratings else self._rater.mu_noob for player in players
        ]

    def update(self, placements, time_seconds):
        """Apply one completed contest, a mapping from participant ID to place."""
        from elo_mmr_py import Contest

        if len(placements) < 2 or any(not isinstance(p, str) or not p for p in placements):
            raise ValueError("each contest needs at least two distinct named players")
        if any(not isfinite(place) for place in placements.values()):
            raise ValueError("finishing positions must be finite")
        ordered = sorted(placements, key=lambda p: (placements[p], p))
        standings = []
        for _, group in groupby(ordered, key=placements.__getitem__):
            group = list(group)
            low = len(standings)
            standings.extend((player, low, low + len(group) - 1) for player in group)
        self._rater.add(Contest(standings=standings, time_seconds=time_seconds))
