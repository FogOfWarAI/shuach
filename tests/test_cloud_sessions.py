# SPDX-License-Identifier: Apache-2.0
import numpy as np

from gamematch.matching.cloud_sessions import cloud_sessions


def test_cloud_groups_and_rental_capacity():
    # Each player can use only their home site, which is also the only reachable host.
    clients = [[0, 99], [99, 0], [0, 99], [99, 0]]
    routes = [[0, 99], [99, 0]]
    args = dict(size=2, render_capacity=2, max_render_ms=10, max_game_ms=30)
    plan = cloud_sessions(clients, routes, [5, 7], [1, 2], **args)
    assert {(s.players, s.host, s.render_sites, s.rental) for s in plan} == {
        ((0, 2), 0, (0, 0), 6), ((1, 3), 1, (1, 1), 9)}
    assert cloud_sessions(clients, routes, [5, 7], [1, 2], groups=[(0, 1), (2, 3)], **args) == ()
    # A distant but affordable host is reachable only by routing through site 0.
    both = cloud_sessions(np.array([[2, 99]] * 3), [[0, 4], [4, 0]], [10, 1], [3, 90],
                          size=3, render_capacity=2, max_render_ms=2, max_game_ms=6)
    assert len(both) == 1 and both[0].host == 1 and both[0].rental == 7
