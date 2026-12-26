# SPDX-License-Identifier: Apache-2.0
import itertools
import unittest

import numpy as np
from scipy.optimize import LinearConstraint

from gamematch.matching.surrogate import assign_roles, recover_teams


class TestPoolProjection(unittest.TestCase):
    def test_mixed_constraints(self):
        p = np.array([[.9, .1], [.9, .1], [.8, .2], [.1, .9], [.1, .7]])
        # Players 0 and 1 may not share the first team.
        constraint = LinearConstraint([[1, 0, 1, 0, 0, 0, 0, 0, 0, 0]], -np.inf, 1)
        allowed = np.ones_like(p, dtype=bool)
        allowed[1, 1] = False
        x = recover_teams(p, [2, 2], allowed=allowed, constraints=[constraint])
        feasible = [z for z in itertools.product([-1, 0, 1], repeat=5)
                    if z.count(0) == z.count(1) == 2 and z[:2] != (0, 0) and z[1] != 1]

        def score(z):
            return sum(p[i, team] for i, team in enumerate(z) if team >= 0)

        self.assertAlmostEqual(score(x), max(map(score, feasible)))
        self.assertIn(tuple(x), feasible)

    def test_infeasibility(self):
        with self.assertRaises(ValueError):
            recover_teams([[.9, .1]], [1, 1])
        with self.assertRaises(ValueError):
            assign_roles(np.eye(2), np.zeros((2, 2), dtype=bool))

    def test_roles(self):
        u = np.array([[9., 8.], [8., 1.]])
        np.testing.assert_equal(assign_roles(u), [1, 0])
