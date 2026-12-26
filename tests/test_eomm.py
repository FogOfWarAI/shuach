# SPDX-License-Identifier: Apache-2.0
import pytest

from gamematch.matching.eomm import pair_eomm


def test_global_cost_and_odd_pool():
    # AB is the cheapest edge but forces an expensive CD match.
    costs = {"ab": 0.0, "cd": 1.0, "ac": 0.2, "bd": 0.2}
    def predict(a, b):
        draw = costs.get(a + b, 0.9)
        return (1 - draw, draw, 0)

    def risk(player, result):
        return float(result == "draw")

    assert pair_eomm("abcd", predict, risk) == [("a", "c"), ("b", "d")]
    assert pair_eomm("abc", predict, risk) == [("a", "b")]


def test_opposite_sides_and_invalid_distribution():
    def risk(player, result):
        return float(player == "b" and result == "loss")

    assert pair_eomm("abc", lambda a, b: (1, 0, 0), risk) != [("a", "b")]
    with pytest.raises(ValueError):
        pair_eomm("ab", lambda a, b: (0, 0, 0), risk)
