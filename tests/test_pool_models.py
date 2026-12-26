# SPDX-License-Identifier: Apache-2.0
import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch is not None, "requires the neural extra")
class TestPoolModels(unittest.TestCase):
    def test_graph_views_and_monotone_forecast(self):
        from gamematch.matching.arena_graphs import arena_histories
        from gamematch.matching.pool_models import MonotoneWaitPredictor

        views = arena_histories([([(0, "a"), (1, "b")], [(2, "c"), (3, "d")])], steps=2)
        self.assertEqual(views[0][0].shape, (16,))
        self.assertEqual(views[2][1][8:].tolist(), [0.]*8)
        model = MonotoneWaitPredictor(3, 4, 4)
        self.assertTrue((model(torch.randn(5, 4, 3)).diff(dim=1) > 0).all())

    def test_attention_symmetries_and_policy_replay(self):
        from gamematch.matching.pool_models import AssignmentGraph, PoolPolicy, TeamComparison

        torch.manual_seed(15)
        x = torch.randn(2, 8, 3)
        scorer = TeamComparison([3])
        teams = x[:, :4].reshape(2, 2, 2, 3)
        torch.testing.assert_close(scorer([teams]), scorer([teams.flip(2)]))
        torch.testing.assert_close(scorer([teams]), -scorer([teams.flip(1)]))
        graph = AssignmentGraph(3, 4)
        allowed = torch.ones(2, 8, 4, dtype=torch.bool)
        torch.testing.assert_close(graph(x, allowed).flip(1), graph(x.flip(1), allowed.flip(1)))
        for active in (False, True):
            policy = PoolPolicy(3, 2, graph=active)
            order, p = policy(x)
            torch.testing.assert_close(order.sort(1).values, torch.arange(8).expand_as(order))
            _, p2 = policy(x, order=order)
            torch.testing.assert_close(p, p2)
            self.assertTrue(torch.isfinite(p2).all())
