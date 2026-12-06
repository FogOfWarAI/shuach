# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 GameMatch contributors

"""Outcome-only rating adapters. Library defaults are recorded, not tuned on test."""

import math
from collections import defaultdict
from functools import partial

import numpy as np
from scipy.special import expit, logit, ndtr

from .yuksel import YukselDuel


class TeamElo:
    """Mean-team Elo; each member receives K*(result-expectation).

    This convention changes a team's mean by K*error. It is explicitly distinct
    from sum-team Elo or variants that divide the member update by team size.
    """

    def __init__(self, k=32.0, scale=400.0):
        self.k, self.scale = k, scale
        self.ratings = defaultdict(float)

    def features(self, teams):
        """Return the difference in mean team ratings on the natural log-odds scale, oriented
        toward the left team."""
        difference = np.mean([self.ratings[p] for p in teams[0]]) - np.mean(
            [self.ratings[p] for p in teams[1]]
        )
        return float(difference * math.log(10) / self.scale)

    def update(self, teams, outcome):
        """Update each team member's rating from a completed result coded as left loss (0),
        draw (1) or win (2)."""
        error = outcome / 2 - expit(self.features(teams))
        for side, team in enumerate(teams):
            for player in team:
                self.ratings[player] += (1 if side == 0 else -1) * self.k * error


class GlickoDuel:
    """Glicko-1 for two individual players, with one game per rating period.

    Each player starts at 1500 with deviation 350. Time between games adds no
    variance (c=0). Outcomes encode left loss/draw/win as 0/1/2. A forecast
    integrates uncertainty in both contestants; each update conditions on the
    pregame state of the opponent. IDs must be distinct and hashable.
    """

    q = math.log(10.0) / 400.0

    def __init__(self):
        self.ratings = {}

    @classmethod
    def _weight(cls, rd):
        return 1.0 / math.hypot(1.0, math.sqrt(3.0) * cls.q * rd / math.pi)

    def _players(self, teams):
        if len(teams) != 2 or len(teams[0]) != 1 or len(teams[1]) != 1:
            raise ValueError("GlickoDuel requires one player on each of two sides")
        left, right = teams[0][0], teams[1][0]
        if left == right:
            raise ValueError("GlickoDuel requires distinct player IDs")
        return left, right

    def state(self, player):
        """Read (rating, deviation) without registering a previously unseen player."""
        return self.ratings.get(player, (1500.0, 350.0))

    def features(self, teams):
        """Return a side-antisymmetric logit of expected score (draw counts half)."""
        left, right = self._players(teams)
        r_a, rd_a = self.state(left)
        r_b, rd_b = self.state(right)
        return self.q * self._weight(math.hypot(rd_a, rd_b)) * (r_a - r_b)

    def _posterior(self, state, opponent, score):
        rating, rd = state
        gradient = self.q * self._weight(opponent[1])
        expected = expit(gradient * (rating - opponent[0]))
        variance = 1.0 / (1.0 / rd**2 + gradient**2 * expected * (1.0 - expected))
        return float(rating + variance * gradient * (score - expected)), math.sqrt(variance)

    def update(self, teams, outcome):
        """Update both players simultaneously after their result becomes available."""
        left, right = self._players(teams)
        if outcome not in (0, 1, 2):
            raise ValueError("Expected a left loss (0), draw (1), or win (2)")
        left_state, right_state = self.state(left), self.state(right)
        score = outcome / 2.0
        self.ratings[left], self.ratings[right] = (
            self._posterior(left_state, right_state, score),
            self._posterior(right_state, left_state, 1.0 - score),
        )


class TrueSkillRating:
    """Track each player's mean and uncertainty with the TrueSkill library.

    features returns a left-side win score on the log-odds scale. update accepts
    the two teams and the observed result (0 for a left loss, 1 for a draw,
    2 for a left win). The caller controls when each result becomes available.
    """

    def __init__(self, draw_probability=0.02):
        import trueskill

        self.environment = trueskill.TrueSkill(draw_probability=draw_probability)
        self.ratings = {}

    def _teams(self, teams):
        for team in teams:
            for player in team:
                if player not in self.ratings:
                    self.ratings[player] = self.environment.create_rating()
        return [[self.ratings[p] for p in team] for team in teams]

    def features(self, teams):
        """Return a clipped left-side log odds from the two teams' Gaussian means,
        uncertainties and performance noise."""
        groups = self._teams(teams)
        delta = sum(r.mu for r in groups[0]) - sum(r.mu for r in groups[1])
        variance = sum(r.sigma**2 + self.environment.beta**2 for team in groups for r in team)
        return float(logit(np.clip(ndtr(delta / math.sqrt(variance)), 1e-8, 1 - 1e-8)))

    def update(self, teams, outcome):
        """Rate the two teams together from a left loss (0), draw (1) or win (2), replacing
        the participants' posterior ratings."""
        ranks = [1, 0] if outcome == 0 else [0, 0] if outcome == 1 else [0, 1]
        updated = self.environment.rate(self._teams(teams), ranks=ranks)
        for players, ratings in zip(teams, updated):
            self.ratings.update(zip(players, ratings))


class OpenSkillRating:
    """Use an OpenSkill team model with a common delayed-feedback replay interface.

    Supports all five Weng–Lin OpenSkill models, with PlackettLuce as the default.
    features returns the left side's win score on the log-odds scale. The rating
    runner fits a separate validation calibrator to obtain loss/draw/win probabilities.
    """

    def __init__(self, algorithm="PlackettLuce"):
        from openskill.models import (
            BradleyTerryFull,
            BradleyTerryPart,
            PlackettLuce,
            ThurstoneMostellerFull,
            ThurstoneMostellerPart,
        )

        algorithms = {
            cls.__name__: cls for cls in (
                PlackettLuce, BradleyTerryFull, BradleyTerryPart,
                ThurstoneMostellerFull, ThurstoneMostellerPart,
            )
        }
        if algorithm not in algorithms:
            raise ValueError(f"Unknown OpenSkill team model: {algorithm}")
        self.environment = algorithms[algorithm]()
        self.ratings = {}

    def _teams(self, teams):
        for team in teams:
            for player in team:
                if player not in self.ratings:
                    self.ratings[player] = self.environment.rating()
        return [[self.ratings[p] for p in team] for team in teams]

    def features(self, teams):
        """Return the left-side win probability from the configured OpenSkill model converted
        to clipped log odds."""
        probability = self.environment.predict_win(self._teams(teams))[0]
        return float(logit(np.clip(probability, 1e-8, 1 - 1e-8)))

    def update(self, teams, outcome):
        """Apply one observed result to the player IDs on the left and right teams.

        The event adapter encodes loss, draw and win as 0, 1 and 2 from the
        left side's perspective. The OpenSkill backend expects one rank per team.
        """
        ranks = [1, 0] if outcome == 0 else [0, 0] if outcome == 1 else [0, 1]
        updated = self.environment.rate(self._teams(teams), ranks=ranks)
        for players, ratings in zip(teams, updated):
            self.ratings.update(zip(players, ratings))


# Existing configs which omit models continue to run the original comparison.
DEFAULT_RATING_MODELS = ("elo", "trueskill", "openskill")
RATING_MODELS = {
    "elo": TeamElo,
    "trueskill": TrueSkillRating,
    "openskill": OpenSkillRating,
    "openskill_bt_full": partial(OpenSkillRating, "BradleyTerryFull"),
    "openskill_bt_part": partial(OpenSkillRating, "BradleyTerryPart"),
    "openskill_tm_full": partial(OpenSkillRating, "ThurstoneMostellerFull"),
    "openskill_tm_part": partial(OpenSkillRating, "ThurstoneMostellerPart"),
}

# A one-on-one model cannot be selected by the native six-on-six Overwatch runner.
REPLAY_MODELS = {
    **RATING_MODELS,
    "glicko_duel": GlickoDuel,
    "yuksel_incremental": partial(YukselDuel, zero_sum=False),
    "yuksel_zero_sum": YukselDuel,
}
