# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest

from gamematch.models.survey_team_effects import MonotoneTeamRating, matchup_terms


def test_three_team_rating_is_equivariant_and_monotone():
    model = MonotoneTeamRating()
    teams = [["a", "b"], ["c"], ["d", "e", "f"]]
    model.skill.update({"a": 2.0, "d": 1.0})
    before = model.probabilities(teams)
    swapped = [teams[2][::-1], teams[0][::-1], teams[1]]
    np.testing.assert_allclose(model.probabilities(swapped), before[[2, 0, 1]])
    assert model.gradients(teams, 0) == pytest.approx(model.gradients(swapped, 1))
    model.skill["b"] += 1.0
    after = model.probabilities(teams)
    assert after[0] > before[0] and np.all(after[1:] < before[1:])
    assert sum(after) == pytest.approx(1)


def test_context_offsets_express_a_cycle_and_preserve_monotone_skill():
    model = MonotoneTeamRating()
    weights = {("paper", "rock"): 1, ("paper", "scissors"): -1, ("rock", "scissors"): 1}
    for a, b in (("paper", "rock"), ("rock", "scissors"), ("scissors", "paper")):
        teams = [[a], [b]]
        terms = matchup_terms(teams)
        offsets = [sum(w * weights[k] for k, w in t.items()) for t in terms]
        assert model.probabilities(teams, offsets)[0] > 0.5
    three = [["rock"], ["paper"], ["scissors"]]
    offsets = [sum(w * weights[k] for k, w in t.items()) for t in matchup_terms(three)]
    np.testing.assert_allclose(model.probabilities(three, offsets), np.repeat(1 / 3, 3))
    model.skill["paper"] += 1
    assert model.probabilities(three, offsets)[1] > 1 / 3
