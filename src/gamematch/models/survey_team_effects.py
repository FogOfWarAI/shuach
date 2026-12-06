"""Shuach adaptations of team monotonicity and separate ally/opponent effects."""

from collections import Counter
from itertools import combinations

import numpy as np
from scipy.special import logsumexp, softmax


class MonotoneTeamRating:
    """Online multi-team softmax over log-mean-exp player skills.

    The public PIE abstract motivates these symmetries. The pooling formula
    and winner-only gradient update are choices specific to this adaptation.
    """

    def __init__(self, temperature=0.5, rate=0.12):
        if temperature <= 0 or rate <= 0:
            raise ValueError("positive temperature and update rate required")
        self.temperature = temperature
        self.rate = rate
        self.skill = Counter()

    def probabilities(self, teams, offsets=None):
        """Return winner probabilities in team order for at least two nonempty rosters.
        Optional finite offsets add one logit per team."""
        if len(teams) < 2 or any(not len(t) for t in teams):
            raise ValueError("at least two nonempty teams required")
        values = [np.asarray([self.skill[p] for p in t]) / self.temperature for t in teams]
        logits = [self.temperature * (logsumexp(v) - np.log(len(v))) for v in values]
        if offsets is not None:
            offsets = np.asarray(offsets, dtype=float)
            if offsets.shape != (len(teams),) or not np.isfinite(offsets).all():
                raise ValueError("one finite context offset per team required")
            logits = np.asarray(logits) + offsets
        return softmax(logits)

    def gradients(self, teams, winner, offsets=None):
        """Return a Counter of signed per-player changes for a zero-based winner index, with
        the learning rate applied. Call skill.update(changes) to commit the observed
        result."""
        if winner not in range(len(teams)):
            raise ValueError("invalid winner index")
        p = self.probabilities(teams, offsets)
        changes = Counter()
        for i, t in enumerate(teams):
            credit = softmax(np.asarray([self.skill[k] for k in t]) / self.temperature)
            for k, weight in zip(t, credit):
                changes[k] += self.rate * (float(i == winner) - p[i]) * weight
        return changes


def matchup_terms(teams):
    """Antisymmetric matchup offsets averaged over opposing teams and slots."""
    if len(teams) < 2 or any(not len(t) for t in teams):
        raise ValueError("at least two nonempty teams required")
    terms = [Counter() for t in teams]
    for i, j in combinations(range(len(teams)), 2):
        weight = 1 / ((len(teams) - 1) * len(teams[i]) * len(teams[j]))
        for a in teams[i]:
            for b in teams[j]:
                if a != b:
                    edge = tuple(sorted((a, b)))
                    sign = weight if a == edge[0] else -weight
                    terms[i][edge] += sign
                    terms[j][edge] -= sign
    return terms


def draft_effects(teams, partners=True, opponents=True):
    """Signed sparse outcome features for a two-team draft.

    Both sides share coefficients. A pair of opponents contributes in opposite
    directions under a side swap. This parameterization is a Shuach choice.
    """
    if len(teams) != 2:
        raise ValueError("two teams required")
    result = Counter()
    for sign, team in zip((1, -1), teams):
        for p in team:
            result[f"hero:{p}"] += sign
        if partners:
            for a, b in combinations(sorted(team), 2):
                result[f"ally:{a}|{b}"] += sign
    if opponents:
        for a in teams[0]:
            for b in teams[1]:
                if a != b:
                    low, high = sorted((a, b))
                    result[f"opp:{low}|{high}"] += 1 if a == low else -1
    return dict(result)
