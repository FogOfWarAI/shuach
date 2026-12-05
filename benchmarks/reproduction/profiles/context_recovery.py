"""Check probability recovery in the implemented player-by-context probit adaptation."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.special import ndtr
from sklearn.metrics import log_loss

from gamematch.models.context_factors import ContextFactorRating


def evaluate():
    results = []
    for contexts in (2, 8, 24):
        rng = np.random.default_rng(980 + contexts)
        n = 3200
        sides = np.argsort(rng.random((n, 48)), axis=1)[:, :4]
        x = sparse.csr_matrix(
            (np.tile([1, 1, -1, -1], n), (np.repeat(np.arange(n), 4), sides.ravel())), shape=(n, 48)
        )
        context = rng.integers(contexts, size=n)
        players = rng.normal(size=(48, 2))
        factors = rng.normal(size=(contexts, 2))
        truth = ndtr(((x @ players) * factors[context]).sum(1))
        y = rng.binomial(1, truth)
        ntrain = 2400
        scores = {}
        for method, c in (("context_free", np.zeros(n, dtype=int)), ("rank_two", context)):
            chains = []
            for seed in (11, 13, 17, 19):
                model = ContextFactorRating(2, sweeps=120, burn_in=60, seed=seed)
                model.fit(x[:ntrain], c[:ntrain], y[:ntrain])
                chains.append(model.probabilities(x[ntrain:], c[ntrain:]))
            mean = np.mean(chains, axis=0)
            scores[method] = {
                "test_log_loss": log_loss(y[ntrain:], mean),
                "probability_rmse": np.mean((mean - truth[ntrain:]) ** 2) ** 0.5,
                "mean_between_chain_prediction_sd": np.std(chains, axis=0, ddof=1).mean(),
            }
        results.append({"contexts": contexts, "estimators": scores})
    return {
        "generative_model": "rank-two probit, 48 agents, two versus two",
        "train": 2400,
        "test": 800,
        "chains": 4,
        "sweeps": 120,
        "burn_in": 60,
        "results": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.write_text(
        json.dumps(evaluate(), indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
