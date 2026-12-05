"""Role composition for ExerQuest personality-pairing experiments."""

import numpy as np


def orientation(traits):
    """Classify rows scored on openness, conscientiousness, extraversion,
    agreeableness and emotional stability, using the study cohort as reference.
    """
    scores = np.asarray(traits, dtype=float)
    if scores.ndim != 2 or scores.shape[1] != 5 or len(scores) < 2 or not np.isfinite(scores).all():
        raise ValueError("expected at least two complete five-trait profiles")
    sd = scores.std(axis=0, ddof=1)
    if np.any(sd == 0):
        raise ValueError("each questionnaire scale must vary in the reference cohort")
    standard = (scores - scores.mean(axis=0)) / sd
    difference = standard[:, :2].mean(1) - standard[:, 2:].mean(1)
    return np.select((difference >= 0.5, difference <= -0.5), ("task", "relationship"), "other")


def compose_pairs(types, requested, seed=0):
    """Fill requested study cells in order. Return disjoint pairs and unused indices."""
    types = np.asarray(types)
    labels = ("task", "relationship", "other")
    if types.ndim != 1 or not np.isin(types, labels).all():
        raise ValueError("unknown participant type")
    rng = np.random.default_rng(seed)
    groups = {kind: list(rng.permutation(np.flatnonzero(types == kind))) for kind in labels}
    pairs = []
    for a, b in requested:
        if a not in groups or b not in groups:
            raise ValueError("unknown study cell")
        if len(groups[a]) >= 1 + (a == b) and groups[b]:
            pairs.append((groups[a].pop(), groups[b].pop()))
    return pairs, sorted(i for group in groups.values() for i in group)
