# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 GameMatch contributors

"""Verify update semantics and match retrieval on original ratings."""

import unittest
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec

import numpy as np

from gamematch.matching.active_elo import MaxInElo
from gamematch.matching.fenwick import FenwickQueue, bucket_gap_risk, empirical_bucket_gap_risk
from gamematch.models.behavioral import BehavioralRating
from gamematch.models.elo_rcc import EloRCC
from gamematch.models.ffa_glicko2 import FFAGlicko2, _period
from gamematch.models.graph_elo import GraphElo
from gamematch.models.hand_scores import HandScoreRating
from gamematch.models.placements import PlacementRating, RaceElo
from gamematch.models.trueskill2 import ModeParameters, TrueSkill2


class AdditionalMethodsTests(unittest.TestCase):
    def test_bucket_gap_probability_boundaries(self):
        self.assertEqual(bucket_gap_risk(0, 10, 5), 0.25)
        self.assertEqual(bucket_gap_risk(1, 10, 10), 0.5)
        self.assertEqual(bucket_gap_risk(2, 10, 5), 1)
        self.assertEqual(bucket_gap_risk(1, 10, 25), 0)
        with self.assertRaises(ValueError):
            bucket_gap_risk(-1, 10, 5)
        counts = np.array([1, 2, 0, 4, 0, 3, 5])
        for j in (0, 1, 2):
            observed = [
                (abs(r - s), a * b)
                for r, a in enumerate(counts)
                for s, b in enumerate(counts)
                if s // 3 - r // 3 == j
            ]
            expected = sum(w for gap, w in observed if gap > 2) / sum(w for _, w in observed)
            self.assertAlmostEqual(empirical_bucket_gap_risk(j, 3, 2, counts), expected)

    def test_ffa_matches_glickman_rating_period(self):
        state = (1500.0, 200.0, 0.06)
        observations = [
            ((1400.0, 30.0, 0.06), 1.0),
            ((1550.0, 100.0, 0.06), 0.0),
            ((1700.0, 300.0, 0.06), 0.0),
        ]
        mean, deviation, volatility = _period(state, observations, 0.5)
        # Glickman's worked example rounds its intermediate values.
        self.assertAlmostEqual(mean, 1464.06, delta=0.02)
        self.assertAlmostEqual(deviation, 151.52, delta=0.02)
        self.assertAlmostEqual(volatility, 0.059996, places=6)

    def test_ffa_decompositions_use_only_specified_information(self):
        places = {"a": 1, "b": 2, "c": 3, "d": 4}
        casual = FFAGlicko2()
        casual.update(places)
        self.assertEqual(len(set(casual.skills("bcd"))), 1)
        np.testing.assert_allclose(casual.win_probabilities("xy"), [0.5, 0.5], atol=1e-10)
        for method in ("strict", "pairs"):
            model = FFAGlicko2(method)
            model.update(places)
            self.assertGreater(model.skills("a")[0], model.skills("d")[0])
        gaps = FFAGlicko2("gaps")
        gaps.update(places, scores={"a": 20, "b": 16, "c": 14, "d": 13})
        a, b, c, d = gaps.skills("abcd")
        self.assertGreater(a, 1500.0)
        self.assertAlmostEqual((1500 - b) / (1500 - d), 4 / 7.0)
        self.assertAlmostEqual((1500 - c) / (1500 - d), 6 / 7.0)

    def test_graph_elo_uses_pregame_opponents_and_replaces_fit(self):
        try:
            if version("gensim") < "4.4":
                self.skipTest("requires compatible Gensim >=4.4")
        except PackageNotFoundError:
            self.skipTest("requires Gensim")
        model = GraphElo(walks=1, length=4, dimensions=8)
        model.fit([(("a", "b"), ("c",), 1)])
        self.assertEqual(model.base, {"a": 1525.0, "b": 1525.0, "c": 1475.0})
        self.assertAlmostEqual(
            model.probability(["a"], ["c"]) + model.probability(["c"], ["a"]), 1.0
        )
        model.fit([(("b",), ("c",), 0)])
        self.assertNotIn("a", model.ratings)

    def test_adaptive_duels_and_hand_update(self):
        model = MaxInElo(4, batch=4, seed=1)
        for _ in range(16):
            pair = model.pair()
            if pair is None:
                break
            a, b = pair
            model.observe(a, b, int(a < b))
        np.testing.assert_allclose(model.inverse, model.inverse.T)
        self.assertTrue(np.isfinite(model.average).all())
        hands = HandScoreRating(beta=0.01)
        self.assertAlmostEqual(
            hands.benchmark_share("a", "b", 20, 30) + hands.benchmark_share("b", "a", 30, 20), 1.0
        )
        hands.update("a", "b", 20, 30, 0, 100)
        self.assertGreater(hands.ratings["a"], 1000.0)
        self.assertEqual(sum(hands.ratings.values()), 2000.0)

    def test_behavioral_weights_preserve_feature_direction(self):
        model = BehavioralRating().fit(
            [[1.0, 0.0], [0.0, 3.0], [2.0, np.nan], [0.0, 4.0]], [1, 0, 1, 0]
        )
        self.assertGreater(model.weights[0], 0.0)
        self.assertLess(model.weights[1], 0.0)
        np.testing.assert_allclose(model.scores([[np.nan, np.nan]]), [0.0])

    @unittest.skipUnless(find_spec("torch"), "requires PyTorch")
    def test_directed_coplay_and_ordinal_payoff_semantics(self):
        from gamematch.models.ordinal_potential import OrdinalPotential
        from gamematch.models.teammate_autoencoder import PerformanceNetwork, TeammateAutoencoder

        graph = PerformanceNetwork()
        graph.observe(["a", "b"], [2.0, 1.0])
        graph.observe(["a", "c"], [-1.0, 3.0])
        self.assertEqual(graph.short["a", "b"], 2.0)
        self.assertAlmostEqual(graph.long["a", "b"], 2.0 - np.exp(-1.0))
        edges = [[np.nan, 2.0, -1.0], [1.0, np.nan, np.nan], [3.0, np.nan, np.nan]]
        auto = TeammateAutoencoder().fit(edges, width=4, dimension=2, epochs=2)
        self.assertCountEqual(auto.recommend(0, [0, 1, 2]), [1, 2])
        observed = np.array([[0.0, 0.2, np.nan], [-0.2, 0.0, 0.4], [np.nan, -0.4, 0.0]])
        estimates = OrdinalPotential(cycles=1, bases=1, hidden=4, epochs=2).fit(observed).payoffs_
        np.testing.assert_allclose(estimates, -estimates.T, atol=1e-6)

    def test_queue_mutations_match_oracle(self):
        rng = np.random.default_rng(3)
        oracle = {}
        index = FenwickQueue(-100, 101, 7)
        for ticket in range(100):
            rating = int(rng.integers(-100, 102))
            oracle[ticket] = rating
            index.add(ticket, rating)
            if ticket % 3 == 0:
                old = next(iter(oracle))
                index.remove(old)
                del oracle[old]
            q = int(rng.integers(-200, 200))
            self.assertEqual(
                index.nearest(q, 7), sorted(oracle, key=lambda p: abs(oracle[p] - q))[:7]
            )
            self.assertEqual(index.rank(q), sum(s < q for s in oracle.values()))
            self.assertEqual(index.count(q, q + 9), sum(q <= s <= q + 9 for s in oracle.values()))

    def test_ffa_handles_ties(self):
        try:
            model = PlacementRating()
        except ModuleNotFoundError as exc:
            if exc.name != "elo_mmr_py":
                raise
            self.skipTest("requires Elo-MMR-Py")
        model.update({"b": 1, "a": 1, "c": 3}, 0)
        first, second, third, new = model.skills(["a", "b", "c", "unknown"])
        self.assertAlmostEqual(first, second)
        self.assertGreater(first, new)
        self.assertLess(third, new)

    def test_race_update_matches_three_equal_skills(self):
        for mode in ("speed", "endure"):
            model = RaceElo(mode, k=1)
            model.update({"a": 1, "b": 2, "c": 3})
            expected = [2 / 3, 1 / 6, -5 / 6] if mode == "speed" else [5 / 6, -1 / 6, -2 / 3]
            np.testing.assert_allclose(model.skills("abc"), expected)

    def test_counter_categories_are_antisymmetric(self):
        m = EloRCC(seed=5)
        for _ in range(12):
            m.update("a", "b", 1)
        self.assertAlmostEqual(m.probability("a", "b") + m.probability("b", "a"), 1.0)
        np.testing.assert_allclose(m.table, -m.table.T)
        self.assertEqual(m.probability("a", "a"), 0.5)

    def test_gaussian_transfer_count_and_quit(self):
        params = ModeParameters(squad_offsets={2: 0.6}, count_models={"kills": (1.0, -0.2, 1.0)})
        m = TrueSkill2({"one": params, "two": params})
        teams = (["a", "b"], ["c", "d"])
        before = m.predict(teams, "one", 0)
        self.assertAlmostEqual(before.sum(), 1)
        self.assertAlmostEqual(before[0], before[2])
        self.assertGreater(m.predict(teams, "one", 0, squad_sizes={"a": 2, "b": 2})[2], before[2])
        m.update(teams, 2, "one", 0, counts={"kills": {"a": 4, "b": 0}}, quitters=("b",))
        self.assertGreater(m.predict((["a"], ["b"]), "two", 1)[2], 0.5)
        self.assertGreater(m.base["a"][0], m.base["b"][0])
        snapshot = m.base.copy()
        with self.assertRaises(ValueError):
            m.update(teams, 0, "one", -1)
        self.assertEqual(m.base, snapshot)
