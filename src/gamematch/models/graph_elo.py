# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 GameMatch contributors

"""Wang's Graph Embedding Augmented Skill Rating System (GElo), section IV."""

from bisect import bisect
from collections import Counter, defaultdict
from math import log, tanh
from random import Random

import numpy as np
from scipy.special import expit


class GraphElo:
    """Offline graph adjustment of chronological, decisive two-side Elo records.

    Each fixture is (first_roster, second_roster, first_won). The first two
    arguments are iterables of distinct player IDs. New players start at 1500.
    """

    def __init__(self, k=50.0, walks=16, length=100, dimensions=300, window=5, seed=1):
        if not np.isfinite(k) or k <= 0 or min(walks, length, dimensions, window) < 1 or length < 2:
            raise ValueError("invalid Elo factor or embedding settings")
        self.k, self.walks, self.length = k, walks, length
        self.dimensions, self.window, self.seed = dimensions, window, seed
        self.base = {}
        self.ratings = {}
        self.active_cutoff = None

    def fit(self, fixtures):
        """Fit on historical fixtures only and replace the previous ratings."""
        from gensim.models import Word2Vec

        base = {}
        ids = {}
        appearances, meetings, balance = Counter(), Counter(), Counter()
        for a, b, won in fixtures:
            a, b = tuple(a), tuple(b)
            if not a or not b or len(set(a + b)) != len(a) + len(b) or won not in (0, 1):
                raise ValueError(
                    "each fixture needs disjoint nonempty rosters and a decisive result"
                )
            appearances.update(a + b)
            for player in a + b:
                ids.setdefault(player, len(ids))
                base.setdefault(player, 1500.0)
            mean_a = np.mean([base[p] for p in a])
            mean_b = np.mean([base[p] for p in b])
            for team, opponent, result in ((a, mean_b, won), (b, mean_a, 1 - won)):
                for p in team:
                    base[p] += self.k * (result - expit(log(10) / 400 * (base[p] - opponent)))
            for p in a:
                for q in b:
                    i, j = ids[p], ids[q]
                    edge = (min(i, j), max(i, j))
                    meetings[edge] += 1
                    balance[edge] += (2 * won - 1) * (1 if i < j else -1)
        if not base:
            raise ValueError("at least one fixture is required")
        neighbors = defaultdict(list)
        for (i, j), count in meetings.items():
            weight = 0.01 if count == 1 else 1 - tanh(abs(balance[i, j]) / count)
            neighbors[i].append((j, weight))
            neighbors[j].append((i, weight))
        transitions = {}
        for i, items in neighbors.items():
            successors, weights = zip(*items)
            cumulative = np.cumsum(weights).tolist()
            transitions[i] = successors, cumulative, cumulative[-1]
        tokens = [str(i) for i in range(len(ids))]
        walks = []
        rng = Random(self.seed)
        for i in range(len(ids)):
            for _ in range(self.walks):
                current = i
                walk = [tokens[current]]
                for _ in range(self.length - 1):
                    choices, cumulative, total = transitions[current]
                    current = choices[bisect(cumulative, rng.random() * total, hi=len(choices) - 1)]
                    walk.append(tokens[current])
                walks.append(walk)
        model = Word2Vec(
            sentences=walks,
            vector_size=self.dimensions,
            window=self.window,
            min_count=1,
            sg=1,
            negative=5,
            workers=1,
            seed=self.seed,
            epochs=5,
            shrink_windows=False,
        )
        counts = np.bincount(list(appearances.values()))
        cutoff = int(np.argmax(np.diff(counts, n=2)) + 1) if len(counts) > 2 else 1
        active = [p for p in ids if appearances[p] >= cutoff]
        vectors = model.wv.get_normed_vectors()
        embedding = {p: vectors[model.wv.key_to_index[tokens[ids[p]]]] for p in active}
        top = embedding[max(active, key=base.__getitem__)]
        bottom = embedding[min(active, key=base.__getitem__)]
        denominator = float(bottom @ top)
        adjusted = base.copy()
        if len(active) >= 2 and abs(denominator) > 1e-8:
            for p, vec in embedding.items():
                similarity = (float(vec @ top) + 1 - float(vec @ bottom)) / 2
                adjusted[p] += self.k * similarity / denominator
        self.base, self.ratings, self.active_cutoff = base, adjusted, cutoff
        return self

    def probability(self, first, second, *, adjusted=True):
        """Predict first-side win probability from frozen mean team scores."""
        ratings = self.ratings if adjusted else self.base
        a, b = tuple(first), tuple(second)
        if not a or not b:
            raise ValueError("both sides must contain a participant")
        gap = np.mean([ratings.get(p, 1500.0) for p in a]) - np.mean(
            [ratings.get(p, 1500.0) for p in b]
        )
        return float(expit(log(10) / 400 * gap))
