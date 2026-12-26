# SPDX-License-Identifier: Apache-2.0
import itertools
import unittest

import numpy as np

from gamematch.matching.engagement_flow import optimize_streak_matching
from gamematch.matching.latency_markov import latency_walk
from gamematch.matching.mean_field import optimal_filter
from gamematch.matching.preferences import latency_groups, nested_round, preference_profile
from gamematch.matching.queue_rules import flexible_duels, party_queue
from gamematch.matching.surrogate import teams_by_roles
from gamematch.matching.team_policies import order_align
from gamematch.matching.wait_budget import plan_waits


class TestPreferenceAllocation(unittest.TestCase):
    def test_asynchronous_latency_walk_reassigns_only_the_movable_player(self):
        distances = [[0, 3, 7], [3, 0, 4], [7, 4, 0]]
        eligible = np.array([[1, 0], [0, 1], [1, 1]], dtype=bool)
        labels, path = latency_walk(distances, eligible, beta=1, steps=3)
        np.testing.assert_array_equal(path, [4, 7, 4, 7])
        np.testing.assert_array_equal(labels, [0, 1, 0])
        eligible[2, 0] = False
        labels, path = latency_walk(distances, eligible, beta=0, steps=2)
        np.testing.assert_array_equal(path, [4, 4, 4])
        np.testing.assert_array_equal(labels, [0, 1, 1])

    def test_strict_wins_with_ties(self):
        a = np.array([1., 1., 3., 5.])
        b = np.array([1., 2., 2., 4.])
        assignment = order_align(a, b)
        self.assertEqual(len(set(assignment)), 4)
        self.assertEqual(sum(a[assignment] > b), max(sum(a[list(p)] > b)
                                                     for p in itertools.permutations(range(4))))

    def test_streak_flow_conserves_mass(self):
        output = optimize_streak_matching([[2.], [0.], [0.]], [[.5]], loss_limit=2)
        np.testing.assert_allclose(output["active_mass"], [2., 2., 1.5])
        with self.assertRaises(ValueError):
            optimize_streak_matching([[2.]], [[1.]])

    def test_primal_plan_and_dual_bound(self):
        p = np.array([[.1, .9], [.2, .6], [.1, .4]])
        waits = np.array([1, 3])
        run = plan_waits(p, waits, 5, change_cost=.1)
        def value(actions):
            return p[np.arange(3), actions].sum() - .1*(np.diff(actions) != 0).sum()
        opt = max(value(a) for a in itertools.product(range(2), repeat=3)
                  if waits[list(a)].sum() <= 5)
        self.assertAlmostEqual(run["objective"], opt)
        self.assertAlmostEqual(value(run["choice"]), opt)
        self.assertGreaterEqual(run["dual_upper_bound"]+1e-8, opt)

    def test_latency_exact_and_feasibility(self):
        coordinates = np.array([0, 1, 4, 10, 20])
        d = np.abs(coordinates[:, None] - coordinates)
        allowed = np.array([[1, 0], [0, 1], [1, 1], [1, 1], [1, 1]], dtype=bool)

        def value(labels):
            return d[labels[:, None] == labels].max()

        optimum = min(value(np.array((0, 1, *x))) for x in itertools.product(range(2), repeat=3))
        self.assertEqual(value(latency_groups(d, allowed, method="exact")), optimum)
        for method in ("minmax", "boundary_first"):
            assignment = latency_groups(d, allowed, method=method)
            self.assertTrue(allowed[np.arange(5), assignment].all())
            self.assertGreaterEqual(value(assignment), optimum)

    def test_preference_stages(self):
        fits = np.array([[1]*6, [0]*6, [1]*6, [1]*6])
        self.assertEqual(nested_round("PC", 3, ["Xbox", "PC", "PC", "PC"],
                                      [1, 1, 1, 0], [3, 3, 15, 3], fits, [1/6]*6, band=2), 1)
        self.assertIsNone(nested_round("other", 3, ["PC"], [1], [3], fits[:1], [1/6]*6, band=1))
        x = preference_profile([[1, 1], [2, 1], [3, 1]], [3, 2, 1])
        self.assertAlmostEqual(x[0], -1)
        self.assertTrue(np.isnan(x[1]))
        mask = np.array([[1, 0], [0, 1], [1, 0], [0, 1]], dtype=bool)
        lineup = teams_by_roles(np.ones((4, 2)), mask)
        self.assertTrue(mask[np.arange(4), lineup[:, 1]].all())
        self.assertEqual(len(np.unique(lineup, axis=0)), 4)

    def test_central_service(self):
        arrivals = list(enumerate([1, 1, 1, 2]))
        self.assertEqual(party_queue(arrivals), ([(3, (0, 1), (3,))], [2]))
        self.assertEqual(party_queue(arrivals, rule="lifo"), ([(3, (1, 2), (3,))], [0]))
        self.assertEqual(party_queue(arrivals, rule="separate"), ([], [0, 1, 2, 3]))
        self.assertEqual(flexible_duels("ABA*", mode="zone"), ([(0, 2), (1, 3)], []))
        self.assertEqual(flexible_duels("ABA*", mode="side"), ([(0, 1), (2, 3)], []))

    def test_gaussian_signal(self):
        gain, scale, after = optimal_filter(.6, .95, .8)
        self.assertAlmostEqual(gain, 1/3)
        self.assertEqual(scale, .6)
        self.assertAlmostEqual(after, .7193283904680347)
