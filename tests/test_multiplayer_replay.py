# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import numpy as np
import pytest


def test_solo_rank_history_excludes_current_game_and_scores_ties(monkeypatch):
    pytest.importorskip("numba")
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "benchmarks/reproduction/followup/profiles")
    )
    from pubg_rank import histories, metrics

    ids = np.array([0, 1, 0, 1])
    places = np.array([1, 2, 2, 1])
    field = np.full(4, 2)
    telemetry = np.array(
        [
            [3, 100, 0, 0, 200, 300, 0],
            [0, 8, 0, 0, 80, 60, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [9, 300, 0, 0, 300, 500, 0],
        ],
        dtype=float,
    )
    x, previous, counts, wins = histories(ids, places, field, telemetry, 1)
    np.testing.assert_array_equal(x[:, 0], [0, 0, 1, 1])
    np.testing.assert_array_equal(x[:, 8], [-100, -100, -50, -100])
    np.testing.assert_array_equal(previous, [-1, -1, -1, -2])
    np.testing.assert_array_equal(counts, [2, 2])
    np.testing.assert_array_equal(wins, [1, 1])
    np.testing.assert_allclose(x[2, 2], 0.03)
    starts = np.array([0, 2, 4])
    np.testing.assert_allclose(
        metrics(starts, places, np.array([2.0, 1.0, 1.0, 2.0])), [[1.0, 0.0, 1.0], [1.0, 0.0, 1.0]]
    )
    tied = metrics(np.array([0, 2]), np.ones(2), np.zeros(2))
    np.testing.assert_allclose(tied, [[2 / 3, 0.5, 1.0]])


def test_ordinal_hybrid_orients_stronger_features_toward_better_places(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "benchmarks/reproduction/followup/profiles")
    )
    from pubg_ordinal import ordinal

    rng = np.random.default_rng(45)
    x = rng.normal(size=(500, 2))
    y = 1 + np.digitize(-x[:, 0] + rng.normal(size=500), [-1, 0, 1])
    weights, fit = ordinal(x, y)
    assert fit["converged"] and fit["levels"] == 4
    assert weights[0] > 0.8
    assert abs(weights).sum() == pytest.approx(1.0)
