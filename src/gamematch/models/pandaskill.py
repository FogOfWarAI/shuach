# SPDX-License-Identifier: Apache-2.0
"""Role-specific postgame performance and contextual/regional ratings (PandaSkill)."""

from collections import defaultdict
from math import sqrt

import numpy as np
from sklearn.preprocessing import MinMaxScaler

FEATURES = (
    "gold_per_minute",
    "cs_per_minute",
    "xp_per_minute",
    "damage_dealt_per_total_kills",
    "damage_dealt_per_total_kills_per_gold",
    "damage_taken_per_total_kills",
    "damage_taken_per_total_kills_per_gold",
    "kla",
    "largest_multi_kill",
    "largest_killing_spree_per_total_kills",
    "wards_placed_per_minute",
    "objective_contest_loserate",
    "objective_contest_winrate",
    "free_kill_ratio",
    "worthless_death_ratio",
)


class RolePerformance:
    """Fit monotone win classifiers by role and rank probabilities against training players."""

    def fit(self, rows, *, trees=2000):
        """Fit one standardized XGBoost classifier and score reference per observed role from
        labeled player rows. Return self."""
        from xgboost import XGBClassifier

        models = {}
        for role, group in rows.groupby("role"):
            if set(group["win"].unique()) != {0, 1}:
                raise ValueError("each training role needs wins and losses")
            scaler = MinMaxScaler()
            features = scaler.fit_transform(group[list(FEATURES)])
            model = XGBClassifier(
                n_estimators=trees,
                learning_rate=0.01,
                n_jobs=2,
                random_state=42,
                monotone_constraints=(1,) * 11 + (-1, 1, 1, -1),
            )
            model.fit(features, group["win"])
            reference = np.sort(model.predict_proba(features)[:, 1])
            models[role] = scaler, model, reference
        if not models or rows["role"].isna().any():
            raise ValueError("expected nonempty observations with known roles")
        self.models = models
        return self

    def scores(self, rows):
        """Return performances in input order, on the 0–100 percentile rank scale."""
        result = np.empty(len(rows))
        if rows["role"].isna().any():
            raise ValueError("missing role")
        for role, idx in rows.groupby("role").indices.items():
            scaler, model, reference = self.models[role]
            p = model.predict_proba(scaler.transform(rows.iloc[idx][list(FEATURES)]))[:, 1]
            lo, hi = np.searchsorted(reference, p, "left"), np.searchsorted(reference, p, "right")
            result[idx] = 50 * (lo + hi + (hi > lo)) / len(reference)
        return result


class PandaSkillRating:
    """Update contextual skills domestically and region strength in cross-region games."""

    def __init__(self):
        from openskill.models import PlackettLuce

        self.backend = PlackettLuce()
        self.players = {}
        self.regions = {}
        self.prior = self.backend.rating()

    def score(self, player, region):
        """Conservative combined rating used to rank players before a new match."""
        person = self.players.get(player, self.prior)
        meta = self.regions.get(region, self.prior)
        return person.mu + meta.mu - 3 * sqrt(person.sigma**2 + meta.sigma**2)

    def update(self, players, regions, performances, transfers):
        """Use completed-game percentiles. transfers marks a change of region per player."""
        n = len(players)
        if (
            n < 2
            or len(set(players)) != n
            or len(regions) != n
            or len(transfers) != n
            or len(performances) != n
            or not np.isfinite(performances).all()
        ):
            raise ValueError("expected aligned player, region, performance and transfer records")
        locals_ = [self.players.get(p, self.prior) for p in players]
        locals_ = [
            self.backend.rating(mu=r.mu, sigma=self.prior.sigma) if moved else r
            for r, moved in zip(locals_, transfers)
        ]
        cross = len(set(regions)) > 1
        # OpenSkill identifies mutable rating objects internally. Each player
        # needs a distinct object even when several newcomers share the prior.
        before = [self.backend.rating(mu=r.mu, sigma=r.sigma) for r in locals_]
        if cross:
            before = []
            for local, region in zip(locals_, regions):
                meta = self.regions.get(region, self.prior)
                before.append(
                    self.backend.rating(mu=meta.mu + local.mu - 3 * local.sigma, sigma=meta.sigma)
                )
        updated = self.backend.rate([[r] for r in before], scores=list(map(float, performances)))
        after = [team[0] for team in updated]
        if not cross:
            self.players.update(zip(players, after))
            return
        grouped = defaultdict(list)
        for region, local, new in zip(regions, locals_, after):
            grouped[region].append((new.mu - local.mu + 3 * local.sigma, new.sigma**2))
        new_meta = {}
        for region, group in grouped.items():
            mu, variance = np.mean(group, axis=0)
            new_meta[region] = self.backend.rating(mu=float(mu), sigma=sqrt(variance))
        self.regions.update(new_meta)
        self.players.update(zip(players, locals_))
