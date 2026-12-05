# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 GameMatch contributors

"""Two-team TrueSkill2 adaptation with per-match Gaussian moment matching."""

from dataclasses import dataclass, field
from math import inf, sqrt

import numpy as np
from scipy.special import ndtr
from scipy.stats import truncnorm


@dataclass(frozen=True)
class ModeParameters:
    """Game-mode constants. Time units must match elapsed times used for drift."""

    weight: float = 1.0
    offset_mean: float = 0.0
    offset_variance: float = 1.0
    performance_variance: float = 1.0
    draw_margin: float = 0.05
    squad_offsets: dict = field(default_factory=dict)
    experience_offsets: tuple = ()
    match_drift: float = 0.0
    time_drift: float = 0.0
    # Map count type to own-performance weight, opponent weight, noise variance/time.
    count_models: dict = field(default_factory=dict)
    quit_threshold: float = 0.0
    quit_noise: float = 1.0

    def __post_init__(self):
        values = (
            self.weight,
            self.offset_mean,
            self.offset_variance,
            self.performance_variance,
            self.draw_margin,
            self.match_drift,
            self.time_drift,
            self.quit_threshold,
            self.quit_noise,
            *self.experience_offsets,
            *self.squad_offsets.values(),
        )
        if (
            not np.isfinite(values).all()
            or min(self.offset_variance, self.performance_variance, self.quit_noise) <= 0
            or min(self.weight, self.draw_margin, self.match_drift, self.time_drift) < 0
            or self.quit_threshold > 0
            or self.squad_offsets.get(1, 0) != 0
        ):
            raise ValueError("invalid skill, performance or drift parameters")
        if any(
            len(v) != 3 or not np.isfinite(v).all() or v[-1] <= 0
            for v in self.count_models.values()
        ):
            raise ValueError("invalid count observation model")


class TrueSkill2:
    """Track independent Gaussian marginals for each base skill and mode offset.

    Within a match, condition on count observations, quits and the sign of the
    performance difference. Censored counts, quit mini-games and the match result
    use sequential Gaussian projections. Parameters are supplied by the caller.
    """

    def __init__(self, modes, *, base_variance=1.0, match_drift=0.0, time_drift=0.0):
        if (
            not np.isfinite([base_variance, match_drift, time_drift]).all()
            or base_variance <= 0
            or min(match_drift, time_drift) < 0
        ):
            raise ValueError("invalid base skill variance")
        self.modes = dict(modes)
        self.base_variance, self.match_drift, self.time_drift = (
            base_variance,
            match_drift,
            time_drift,
        )
        self.base, self.offset, self.experience = {}, {}, {}

    def _prior(self, teams, mode, time, squad_sizes):
        config = self.modes[mode]
        if len(teams) != 2 or not all(len(t) for t in teams) or not np.isfinite(time):
            raise ValueError("two nonempty teams and a finite time required")
        ids = [p for team in teams for p in team]
        if len(ids) != len(set(ids)):
            raise ValueError("players must be distinct")
        n = len(ids)
        mu, var = np.zeros(2 * n), np.empty(2 * n)
        for i, player in enumerate(ids):
            b, v, t = self.base.get(player, (0.0, self.base_variance, time))
            o, w, u = self.offset.get(
                (player, mode), (config.offset_mean, config.offset_variance, time)
            )
            if time < max(t, u):
                raise ValueError("dated matches must be chronological for each player")
            mu[i], mu[n + i] = b, o
            var[i], var[n + i] = (
                v + self.time_drift * (time - t),
                w + config.time_drift * (time - u),
            )
        projection = np.hstack((config.weight * np.eye(n), np.eye(n)))
        bonus = []
        for side in teams:
            for player in side:
                size = squad_sizes.get(player, 1)
                if size < 1 or size > len(side) or int(size) != size:
                    raise ValueError("invalid squad size")
                bonus.append(config.squad_offsets.get(size, 0.0))
        return ids, mu, var, projection, projection @ mu + bonus

    def predict(self, teams, mode, time, *, squad_sizes=None):
        """Full-participation pre-match left loss, draw and win probabilities."""
        cfg = self.modes[mode]
        _, _, var, proj, perf = self._prior(teams, mode, time, squad_sizes or {})
        signs = np.r_[np.ones(len(teams[0])), -np.ones(len(teams[1]))]
        difference = signs @ perf
        sd = sqrt(((signs @ proj) ** 2) @ var + len(signs) * cfg.performance_variance)
        loss = ndtr((-cfg.draw_margin - difference) / sd)
        win = ndtr((difference - cfg.draw_margin) / sd)
        return np.array([loss, max(0.0, 1 - loss - win), win])

    def update(
        self,
        teams,
        outcome,
        mode,
        time,
        *,
        duration=1.0,
        played=None,
        squad_sizes=None,
        counts=None,
        quitters=(),
    ):
        """Update after the match. outcome is 0/1/2 for a left loss/draw/win."""
        cfg = self.modes[mode]
        ids, mu, var, proj, perf = self._prior(teams, mode, time, squad_sizes or {})
        if outcome not in (0, 1, 2) or (outcome == 1 and cfg.draw_margin == 0):
            raise ValueError("unknown or impossible result")
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError("match duration must be positive")
        n = len(ids)
        played = played or {}
        active = np.array([played.get(p, duration) for p in ids]) / duration
        if not ((0 <= active) & (active <= 1)).all():
            raise ValueError("time played must fall within match duration")
        sides = np.arange(n) < len(teams[0])
        if min(active[sides].sum(), active[~sides].sum()) <= 0:
            raise ValueError("each side must have positive participation")
        if not set(quitters).issubset(ids):
            raise ValueError("unknown quitter")
        # Explicitly keep joint covariance during the match, projecting to
        # independent marginals only when persisting cross-match state.
        cross = proj * var
        cov = np.block(
            [
                [np.diag(var), cross.T],
                [cross, cross @ proj.T + np.eye(n) * cfg.performance_variance],
            ]
        )
        mean = np.r_[mu, perf]

        def observe(weights, noise, lo, hi):
            vector = cov[:, 2 * n :] @ weights
            variance = weights @ vector[2 * n :] + noise
            center = weights @ mean[2 * n :]
            if lo == hi:
                shift, shrink = lo - center, 1.0
            else:
                sd = sqrt(variance)
                z, vz = truncnorm.stats((lo - center) / sd, (hi - center) / sd, moments="mv")
                shift, shrink = z * sd, 1 - vz
            mean[:] += vector * (shift / variance)
            cov[:] -= np.outer(vector, vector) * (shrink / variance)

        for i, player in enumerate(ids):
            opponent = active * (sides != sides[i]) / active[sides == sides[i]].sum()
            for name, observed in (counts or {}).items():
                own, other, noise = cfg.count_models[name]
                if player not in observed:
                    continue
                value = observed[player]
                exposure = active[i] * duration
                if not np.isfinite(value) or value < 0 or (exposure == 0 and value > 0):
                    raise ValueError("invalid count or exposure")
                if exposure > 0:
                    weights = other * exposure * opponent
                    weights[i] = own * exposure
                    observe(weights, noise * exposure, -inf if value == 0 else value, value)
            if player in quitters:
                weights = -opponent
                weights[i] = 1.0
                observe(weights, cfg.quit_noise, -inf, cfg.quit_threshold)
        intervals = (
            (-inf, -cfg.draw_margin),
            (-cfg.draw_margin, cfg.draw_margin),
            (cfg.draw_margin, inf),
        )
        observe(np.where(sides, active, -active), 0.0, *intervals[outcome])
        for i, player in enumerate(ids):
            key = (player, mode)
            experience = self.experience.get(key, 0)
            gain = (
                cfg.experience_offsets[min(experience, len(cfg.experience_offsets) - 1, 200)]
                if cfg.experience_offsets
                else 0.0
            )
            self.base[player] = (mean[i], cov[i, i] + self.match_drift, time)
            self.offset[key] = (mean[n + i] + gain, cov[n + i, n + i] + cfg.match_drift, time)
            self.experience[key] = experience + 1
