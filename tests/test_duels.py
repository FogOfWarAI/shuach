# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Shuach contributors

import unittest

from gamematch.catalog import compatibility
from gamematch.data.events import MatchEvent
from gamematch.matching.duels import pair_duels
from gamematch.matching.queue import simulate_duel_queue
from gamematch.models.ratings import GlickoDuel
from gamematch.rating_runner import replay


class GlickoDuelTests(unittest.TestCase):
    teams = (("a",), ("b",))

    def test_one_opponent_update_and_symmetric_forecast(self):
        model = GlickoDuel()
        model.ratings.update({"a": (1500, 200), "b": (1400, 30)})
        score = model.features(self.teams)
        self.assertGreater(score, 0)
        self.assertAlmostEqual(score, -model.features(self.teams[::-1]))
        reverse = GlickoDuel()
        reverse.ratings.update(model.ratings)
        reverse.update(self.teams[::-1], 0)
        model.update(self.teams, 2)
        # Glickman's Eqs. 1–4, applied to the first opponent of his worked example.
        self.assertAlmostEqual(model.state("a")[0], 1563.43204858129)
        self.assertAlmostEqual(model.state("a")[1], 175.22023356952)
        self.assertEqual(model.ratings, reverse.ratings)

    def test_cold_draw_and_invalid_events(self):
        model = GlickoDuel()
        self.assertEqual(model.features(self.teams), 0)
        self.assertEqual(model.state("a"), (1500, 350))
        self.assertEqual(model.ratings, {})
        for teams, result in [
            ((("a", "c"), ("b",)), 2), ((("a",), ("a",)), 0), (self.teams, 3),
        ]:
            with self.assertRaises(ValueError):
                model.update(teams, result)
        self.assertEqual(model.ratings, {})
        model.update(self.teams, 1)
        self.assertEqual(model.state("a"), model.state("b"))
        self.assertEqual(model.state("a")[0], 1500)
        self.assertLess(model.state("a")[1], 350)

    def test_replay_observes_strict_feedback_clock(self):
        events = [
            MatchEvent("1", 10, 20, self.teams, 2, 0),
            MatchEvent("2", 20, 40, self.teams, 1, 0),
            MatchEvent("3", 21, 41, self.teams, 0, 0),
        ]
        scores, counts, _ = replay(events, "glicko_duel")
        self.assertEqual(scores[:2].tolist(), [0, 0])
        self.assertGreater(scores[2], 0)
        self.assertEqual(counts[:, 0].tolist(), [0, 0, 1])
        self.assertEqual(compatibility("glicko_duel", "duel-ratings")["execution"], "external_driver")
        self.assertFalse(compatibility("glicko_duel", "overwatch-ratings")["input_compatible"])


class OpponentSelectionTests(unittest.TestCase):
    def test_target_formula_recent_history_and_zero_window(self):
        ratings = dict(zip("abcd", (1000, 1100, 1200, 1300)))
        history = {"a": [0, 0, 1], "d": [1, 0]}
        # With n=1 the winner seeks rating +400 log10(3), the loser the reverse.
        self.assertEqual(pair_duels(ratings, history, window=1), [("b", "d"), ("a", "c")])
        self.assertEqual(pair_duels(ratings, history, window=0), [("a", "b"), ("c", "d")])
        self.assertEqual(history["a"], [0, 0, 1])

    def test_ties_odd_pool_and_empty_history(self):
        self.assertEqual(pair_duels({"b": 1, 2: 1, "a": 1}, {}), [("b", 2)])
        self.assertEqual(pair_duels({}, {}), [])
        self.assertEqual(pair_duels({"one": 4}, {}), [])

    def test_rejects_invalid_observations(self):
        for ratings, history, options in [
            ({"a": 1}, {"a": [0.5]}, {}), ({"a": float("inf")}, {}, {}),
            ({}, {}, {"scale": 0}), ({}, {}, {"window": -1}),
        ]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                pair_duels(ratings, history, **options)


class QueueTests(unittest.TestCase):
    def simulate(self, entrants, *, base=10, wider=50, after=5, limit=9):
        return simulate_duel_queue(
            entrants, base_gap=base, widened_gap=wider, widen_after=after, max_wait=limit
        )

    def test_widens_on_oldest_clock_without_new_arrival(self):
        entrants = [("young", 4, 1049), ("old", 1, 1000)]
        self.assertEqual(self.simulate(entrants), ([("old", "young", 6)], []))
        self.assertEqual(self.simulate(entrants, wider=10), ([], [("old", 10), ("young", 13)]))

    def test_same_time_arrival_before_expiry_and_inclusive_bound(self):
        entrants = [("a", 0, 1000), ("b", 9, 1050), ("c", 9, 500)]
        self.assertEqual(self.simulate(entrants), ([("a", "b", 9)], [("c", 18)]))
        self.assertEqual(self.simulate(entrants, after=10), ([], [("a", 9), ("b", 18), ("c", 18)]))

    def test_nearest_peer_then_stable_arrival_tie_and_complete_exits(self):
        entrants = [(None, 1, 1000), (1, 1, 1009), ("y", 1, 997), ("z", 1, 1003)]
        self.assertEqual(self.simulate(entrants), ([(None, "y", 1), (1, "z", 1)], []))
        self.assertEqual(self.simulate([("a", 5, 1)], limit=0), ([], [("a", 5)]))
        self.assertEqual(self.simulate([]), ([], []))

    def test_rejects_duplicate_tickets_invalid_gaps_and_nonfinite_time(self):
        for entrants, options in [
            ([("id", 0, 1), ("id", 1, 2)], {}), ([], {"base": 60}),
            ([], {"limit": -1}), ([("id", float("nan"), 1)], {}),
        ]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.simulate(entrants, **options)
