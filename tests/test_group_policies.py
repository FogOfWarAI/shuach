import itertools
import unittest

import numpy as np

from gamematch.matching.active_pairs import learn_gaps, learn_ranking
from gamematch.matching.group_learning import group_learning, mechanic_counts
from gamematch.matching.team_policies import interval_partition, optimal_release, release_teams


class TestGroupPolicies(unittest.TestCase):
    def test_censored_wait_and_parity(self):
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
