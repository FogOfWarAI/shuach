# SPDX-License-Identifier: Apache-2.0
import itertools
import unittest

import numpy as np

from gamematch.matching.active_pairs import check_ranking, compare_layer, learn_gaps, learn_ranking
from gamematch.matching.group_learning import group_learning, mechanic_counts
from gamematch.matching.team_policies import (
    interval_partition,
    optimal_release,
    release_equilibria,
    release_teams,
)


class TestGroupPolicies(unittest.TestCase):
    def test_fixed_budget_parallel_majority(self):
        # eps=.125, delta=.5 gives ceil(128*log(4)) = 178 rounds.
        calls = []
        def draws(pairs):
            calls.append(pairs)
            return (1, len(calls) <= 89)
        out = compare_layer([("A","B"),("C","D")], draws, epsilon=.125, delta=.5)
        self.assertEqual(len(calls), 178)
        self.assertEqual(out["left_wins"], [178, 89])
        self.assertEqual(out["winners"], ["A", "D"])
        self.assertEqual(out["confident"], [True, False])
        with self.assertRaises(ValueError):
            compare_layer([("A","B"),("A","C")], draws, epsilon=.1, delta=.05)

    def test_check_ranking_confident_edge_and_endpoints(self):
        def oracle(pairs):
            self.assertEqual(sorted(p for pair in pairs for p in pair), [0, 1, 2, 3])
            return [int(i < j) for i, j in pairs]
        out = check_ranking([0, 2, 1, 3], oracle, epsilon=.1, delta=.2)
        self.assertEqual(out["adjacent_certificates"], [True, False, True])
        self.assertEqual(out["certified"], [True, False, False, True])

    def test_censored_wait_and_parity(self):
        self.assertEqual(release_equilibria(1, .5, .5, 1), ("greedy", "patient"))
        self.assertEqual(release_equilibria(1, .5, .125, 2), ())
        self.assertEqual(release_equilibria(1, 1, 0, 2), ("greedy", "patient"))
        self.assertEqual(optimal_release(2, .5, 2), "patient")
        self.assertEqual(optimal_release(2, 1., 100), "greedy")
        out = release_teams([1, 0, 0, 0, 1], 2, "patient")
        t, left, right = out["matches"][0]
        self.assertEqual((t, out["unserved"], out["imbalanced_games"]), (4, [3], 0))
        self.assertEqual(out["total_wait"], sum(t-p for p in left+right) + t-3)

    def test_partition(self):
        skills = [10, 5, 13, 0, 2, 4, 9, 8]
        for left, right in interval_partition(skills, 2):
            selected = left + right
            best = min(abs(2*sum(skills[p] for p in pair) - sum(skills[p] for p in selected))
                       for pair in itertools.combinations(selected, 2))
            self.assertEqual(abs(sum(skills[p] for p in left) - sum(skills[p] for p in right)), best)

    def test_active_stopping_and_perfect_rounds(self):
        def oracle(pairs):
            self.assertEqual(sorted(p for pair in pairs for p in pair), list(range(4)))
            return [int(i < j) for i, j in pairs]

        out = learn_ranking([2, 1, 3, 0], oracle)
        self.assertTrue(out["certified"])
        self.assertEqual(out["ranking"], [0, 1, 2, 3])
        self.assertTrue(learn_gaps(out["ranking"], oracle)["certified"])
        self.assertFalse(learn_gaps(out["ranking"], oracle, max_rounds=1)["certified"])

    def test_group_search(self):
        h = {i: ([[1, 0, 0]], [[.6, .7]]) for i in range(5)}
        result = group_learning(h, [2, 3], candidates=3)
        self.assertEqual(sorted(p for g in result["groups"] for p in g), list(range(5)))
        np.testing.assert_allclose(result["learning_state"], [.6, .7])
        np.testing.assert_equal(mechanic_counts([.3, .2, .5], 10), [3, 2, 5])
