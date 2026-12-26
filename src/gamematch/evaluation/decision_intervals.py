# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Shuach contributors

"""Paired bootstrap intervals for synthetic decision regret.

Kept free of PyTorch so the statistical contract can be tested from a base
installation, independently of the runner that produces the artifacts.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np


def world_lobby_bootstrap(delta, replicates, seed):
    """Resample worlds, then independently draw lobbies for each selected world."""
    if type(replicates) is not int or replicates < 100:
        raise ValueError("At least 100 bootstrap replicates are required")
    delta = np.asarray(delta, dtype=float)
    if delta.ndim != 2 or min(delta.shape) < 2:
        raise ValueError("Require at least two worlds and two lobbies per world")
    if not np.isfinite(delta).all():
        raise ValueError("Decision regrets must be finite")
    worlds, lobbies = delta.shape
    # A lobby index is local to one world. Sort after forming paired differences
    # so a row permutation cannot affect even the finite Monte Carlo estimate.
    ordered = np.sort(delta, axis=1)
    rng = np.random.default_rng(seed)
    draws = np.empty(replicates)
    for i in range(replicates):
        selected = rng.integers(worlds, size=(worlds, 1))
        rows = rng.integers(lobbies, size=(worlds, lobbies))
        draws[i] = ordered[selected, rows].mean()
    means = ordered.mean(axis=1)
    return {
        "metric": "decision_regret",
        "delta_first_minus_second": float(means.mean()),
        "interval_level": 0.95,
        "percentile_interval": np.quantile(draws, [0.025, 0.975]).tolist(),
        "n_examples": lobbies,
        "n_seed_pairs": worlds,
        "n_clusters": worlds * lobbies,
        "paired_seed_mean_differences": means.tolist(),
        "paired_seed_sample_sd": float(means.std(ddof=1)),
        "replicates": replicates,
        "bootstrap_seed": seed,
        "method": "hierarchical bootstrap of worlds and lobbies within each world",
        "estimand": "mean across worlds of within-lobby paired regret differences",
    }


def build_decision_confidence(output, replicates=1000, seed=0):
    """Aggregate saved per-seed regret into paired bootstrap intervals.

    Args:
        output: Run directory containing ``<world>/<model>/decisions.npz``.
        replicates: Paired bootstrap draws, at least 100.
        seed: RNG seed for reproducible percentile intervals.

    Returns:
        A JSON-serializable payload with single-group intervals for every
        (mechanism, model, variant, solver) cell and exact-minus-random
        contrasts. Lobbies are evaluation clusters; hidden worlds are the
        paired resampling units.
    """
    output = Path(output)
    grouped = defaultdict(dict)
    for path in sorted(output.glob("*/*/decisions.npz")):
        parts = path.relative_to(output).parts
        if len(parts) != 3 or parts[2] != "decisions.npz" or "-seed-" not in parts[0]:
            continue
        kind, seed_text = parts[0].rsplit("-seed-", 1)
        try:
            world_seed = int(seed_text)
        except ValueError:
            continue
        with np.load(path, allow_pickle=False) as handle:
            for key in handle.files:
                if not key.endswith("_regret"):
                    continue
                variant, solver = key[: -len("_regret")].rsplit("_", 1)
                values = np.asarray(handle[key], dtype=np.float64)
                if values.ndim != 1 or not np.isfinite(values).all():
                    raise ValueError(f"Invalid per-lobby regret vector: {path}/{key}")
                bucket = grouped[(kind, parts[1], variant, solver)]
                if world_seed in bucket:
                    raise ValueError(f"Duplicate world seed: {path}/{key}")
                bucket[world_seed] = values

    def stacked(by_seed):
        seeds = sorted(by_seed)
        if len(seeds) < 2:
            return None, seeds
        lengths = {len(by_seed[s]) for s in seeds}
        if len(lengths) != 1 or min(lengths) < 2:
            return None, seeds
        return np.stack([by_seed[s] for s in seeds]), seeds

    intervals = []
    for identity, by_seed in sorted(grouped.items()):
        delta, seeds = stacked(by_seed)
        entry = {"identity": list(identity), "n_world_seeds": len(seeds), "world_seeds": seeds}
        if delta is None:
            entry["status"] = "insufficient_or_unaligned_seed_replicates"
            intervals.append(entry)
            continue
        entry.update(world_lobby_bootstrap(delta, replicates, seed))
        entry["status"] = "estimated"
        entry["single_group_interval"] = True
        entry["estimand"] = (
            "mean decision regret; the delta itself is regret, so this is a "
            "single-group percentile interval compared against zero"
        )
        intervals.append(entry)

    contrasts = []
    for kind, model, variant in sorted({(k, m, v) for k, m, v, _ in grouped}):
        exact = grouped.get((kind, model, variant, "exact"), {})
        random = grouped.get((kind, model, variant, "random"), {})
        if set(exact) != set(random) or any(exact[s].shape != random[s].shape for s in exact):
            continue
        delta, seeds = stacked({s: exact[s] - random[s] for s in exact})
        if delta is None:
            continue
        contrasts.append(
            {
                "identity": [kind, model, variant],
                "comparison": "exact_minus_random",
                "n_world_seeds": len(seeds),
                "world_seeds": seeds,
                "status": "estimated",
                **world_lobby_bootstrap(delta, replicates, seed),
            }
        )
    return {
        "status": "completed",
        "method": "hierarchical bootstrap of worlds and independent within-world lobbies",
        "interval_level": 0.95,
        "replicates": replicates,
        "bootstrap_seed": seed,
        "limitations": [
            "Intervals condition on fitted scorers and the sampled synthetic worlds",
            "Synthetic known-mechanism evidence; not an online human trial",
            "Oracle regret uses the same hidden generator that produced the labels",
            "Exploratory marginal intervals; no multiple-comparison correction",
        ],
        "single_group_intervals": intervals,
        "solver_contrasts": contrasts,
    }
