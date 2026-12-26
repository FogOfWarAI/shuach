# SPDX-License-Identifier: Apache-2.0
"""OptMatch hero relationship weights, embeddings and pre-draft player vectors."""

from collections import Counter, defaultdict
from itertools import combinations, product

import numpy as np
import torch
from torch.nn import functional as F


def arena_histories(games, *, width=8, steps=200, seed=0):
    """Fit equations 3–12 of OptMatch to completed games only.

    Each record is (winner, loser). Each side contains (player, hero) tuples.
    Returns a dict mapping player to (synergy, suppression, numeric features).
    The two graph views concatenate selection- and win-weighted hero vectors.
    Numeric features are log games played and smoothed win fraction. An unseen
    player can be represented by zeros in each graph plus [0, .5].
    """
    if width < 1 or steps < 1:
        raise ValueError("positive embedding width and optimization steps required")
    synergy, suppression = Counter(), Counter()
    picks, wins = defaultdict(Counter), defaultdict(Counter)
    heroes = {}
    for won, lost in games:
        if not len(won) or len(won) != len(lost):
            raise ValueError("expected complete opposing rosters")
        if len({p for p, _ in (*won, *lost)}) != 2 * len(won):
            raise ValueError("players must be distinct within each game")
        sides = []
        for side, sign in ((won, 1), (lost, -1)):
            indices = []
            for player, hero in side:
                h = heroes.setdefault(hero, len(heroes))
                picks[player][h] += 1
                if sign == 1:
                    wins[player][h] += 1
                indices.append(h)
            if len(set(indices)) != len(indices):
                raise ValueError("a hero must be unique within each team")
            sides.append(indices)
            for a, b in combinations(indices, 2):
                synergy[a, b] += sign
                synergy[b, a] += sign
        suppression.update(product(*sides))
    if not heroes:
        raise ValueError("expected nonempty game history")
    generator = torch.Generator().manual_seed(seed)
    views = []
    for edges, signed in ((synergy, True), (suppression, False)):
        n = len(heroes)
        w = torch.zeros(n, n)
        for edge, value in edges.items():
            w[edge] = value
        mass = w.abs().sum()
        if mass == 0:
            views.append(np.zeros((n, width), dtype=np.float32))
            continue
        freq = w.abs()/mass
        z, context = [torch.nn.Parameter(torch.randn(n, width, generator=generator)*.1)
                      for _ in range(2)]
        opt = torch.optim.Adam((z, context), lr=.03)
        sign = w.sign()
        for _ in range(steps):
            logits = z @ context.T
            if signed:
                logits = sign * logits
            loss = -(freq * logits.log_softmax(1)).sum()
            if signed:
                loss = loss + (freq * F.softplus(-sign*(z @ z.T))).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        views.append(z.detach().numpy())

    def pooled(view, counts):
        if not counts:
            return np.zeros(width, dtype=np.float32)
        ids = np.fromiter(counts, dtype=int)
        weight = np.fromiter(counts.values(), dtype=np.float32)
        return (weight / weight.sum()) @ view[ids]

    result = {}
    for player, chosen in picks.items():
        won = wins[player]
        graphs = [np.concatenate([pooled(view, chosen), pooled(view, won)]) for view in views]
        total = sum(chosen.values())
        basic = np.array([np.log1p(total), (sum(won.values())+.5)/(total+1)], dtype=np.float32)
        result[player] = (*graphs, basic)
    return result
