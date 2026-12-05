"""Forecast held-out LoL games with a league-conditioned player skill matrix."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from replay import read
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from gamematch.models.context_factors import ContextFactorRating


def evaluate(directory):
    data = read(directory)
    leagues = pd.read_csv(directory / "raw/game_metadata.csv", usecols=["game_id", "league_id"])
    league = leagues.set_index("game_id").league_id.fillna(-1)
    rng = np.random.default_rng(49)
    vocab = {}
    splits = []
    for start, end, count in (("2022", "2024", 4000), ("2024-01-02", "2025", 2000)):
        subset = data[(data.date >= start) & (data.date < end)]
        fixtures = subset.player_id.to_numpy().reshape(-1, 10)
        sample = np.sort(rng.choice(len(fixtures), count, replace=False))
        roster = fixtures[sample]
        targets = subset.win.to_numpy()[::10][sample].astype(int)
        contexts = league.loc[subset.game_id.to_numpy()[::10][sample]].to_numpy()
        if not splits:
            vocab = {p: i for i, p in enumerate(dict.fromkeys(roster.ravel()))}
        players = np.array([vocab.get(p, -1) for p in roster.ravel()])
        known = players >= 0
        sides = np.tile(np.repeat([1.0, -1.0], 5), count)
        design = sparse.csr_matrix(
            (sides[known], (np.repeat(np.arange(count), 10)[known], players[known])),
            shape=(count, len(vocab)),
        )
        splits.append((design, contexts, targets, int((~known).sum())))
    train, test = splits
    x, contexts, y, _ = train
    model = ContextFactorRating(seed=49).fit(x, contexts, y)
    p = model.probabilities(test[0], test[1])
    pooled = ContextFactorRating(seed=49).fit(x, [0] * len(y), y)
    shared = LogisticRegression(fit_intercept=False, max_iter=500).fit(x, y)

    def metrics(pred):
        return {
            "log_loss": float(log_loss(test[2], pred)),
            "auc": float(roc_auc_score(test[2], pred)),
        }

    return {
        "seed": 49,
        "training_games": len(y),
        "test_games": len(p),
        "training_leagues": len(set(contexts)),
        "unseen_test_player_slots": test[3],
        "unseen_test_league_games": int((~np.isin(test[1], contexts)).sum()),
        "context_factor_probit": metrics(p),
        "shared_context_probit": metrics(pooled.probabilities(test[0], [0] * len(p))),
        "shared_player_logistic": metrics(shared.predict_proba(test[0])[:, 1]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(evaluate(args.data), indent=2) + "\n", encoding="utf-8", newline="\n"
    )
