# SPDX-License-Identifier: Apache-2.0
"""Seven signed player, champion and player–champion roster models (2017)."""

from collections import Counter

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression

HYPOTHESES = {
    "H1": ("player",),
    "H2": ("champion",),
    "H3": ("pair",),
    "H4": ("player", "champion"),
    "H5": ("player", "pair"),
    "H6": ("champion", "pair"),
    "H7": ("player", "champion", "pair"),
}


class SkillDecomposition:
    """Fit regularized roster log odds. Members are (player ID, champion ID) tuples."""

    def __init__(self, hypothesis="H7", *, c=1.0):
        if hypothesis not in HYPOTHESES or not np.isfinite(c) or c <= 0:
            raise ValueError("expected H1 through H7 and positive regularization parameter C")
        self.components = HYPOTHESES[hypothesis]
        self.c = c

    def _design(self, fixtures, vocab, grow):
        cols, vals, indptr = [], [], [0]
        for left, right in fixtures:
            if not len(left) or len(left) != len(right):
                raise ValueError("expected nonempty equal-sized teams")
            counts = Counter()
            seen = set()
            for side, team in ((1, left), (-1, right)):
                for player, champion in team:
                    if player in seen:
                        raise ValueError("a player cannot appear twice in a match")
                    seen.add(player)
                    parts = {
                        "player": (player,),
                        "champion": (champion,),
                        "pair": (player, champion),
                    }
                    for component in self.components:
                        key = (component, *parts[component])
                        idx = vocab.setdefault(key, len(vocab)) if grow else vocab.get(key)
                        if idx is not None:
                            counts[idx] += side
            for idx, count in counts.items():
                if count:
                    cols.append(idx)
                    vals.append(count)
            indptr.append(len(cols))
        return csr_matrix((vals, cols, indptr), shape=(len(indptr) - 1, len(vocab)), dtype=float)

    def fit(self, fixtures, labels):
        """Learn a feature vocabulary and logistic weights from the training fixtures and
        their binary results. Return self."""
        vocab = {}
        x = self._design(fixtures, vocab, True)
        if set(labels) != {0, 1} or len(labels) != x.shape[0]:
            raise ValueError("expected binary results for all training matches")
        model = LogisticRegression(C=self.c, fit_intercept=False, solver="liblinear", max_iter=300)
        model.fit(x, labels)
        self.model, self.vocab = model, vocab
        return self

    def probabilities(self, fixtures):
        """Score fixtures with the frozen vocabulary and return one fitted positive-class
        probability per fixture."""
        return self.model.predict_proba(self._design(fixtures, self.vocab, False))[:, 1]
