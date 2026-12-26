# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest
import torch
from scipy.special import expit

from gamematch.evaluation.stacked_calibration import StackedCalibration
from gamematch.matching.cinder import Cinder
from gamematch.matching.exergame import compose_pairs, orientation, score_tipi
from gamematch.matching.network_coordinates import GeographicLatency
from gamematch.models.batch_ratings import ThroughTime, hypernode_skills, whole_history
from gamematch.models.churn import OutcomeChurn
from gamematch.models.compositions import GameAvatarEmbedding, NeuralCounterTable, NeuralRatingTable
from gamematch.models.context_factors import ContextFactorRating
from gamematch.models.dd_elo import DDElo
from gamematch.models.graph_contrast import GraphContrast
from gamematch.models.movda import MOVDA
from gamematch.models.nice import choice_factors
from gamematch.models.pandaskill import PandaSkillRating
from gamematch.models.proficiency import ProficiencyCongruency
from gamematch.models.team_profiles import GhostReconProfiles, TeamPlayerEffect, enjoyment_targets
from gamematch.models.telemetry_evidence import later_record
from gamematch.models.yuksel import YukselDuel


def test_whole_history_known_map_and_stationary_draw():
    fixtures = [(1, "a", "b", 1.0)] * 4
    state = whole_history(fixtures)
    a, b = state["a"], state["b"]
    assert a == pytest.approx(-b)
    assert 4 * (expit(a - b) - 1) + 2 * expit(a) - 1 == pytest.approx(0, abs=1e-6)
    assert whole_history([(1, 0, 1, 0.5), (5, 0, 1, 0.5)]) == {0: 0.0, 1: 0.0}
    with pytest.raises(ValueError):
        whole_history([])


def test_funnet_simulated_feedback_preserves_missing_and_tied_ranks():
    players = np.tile([1, 2], 5)
    increasing = np.repeat(np.arange(10)[:, None], 11, axis=1)
    latent, replies = enjoyment_targets(players, increasing, seed=13)
    np.testing.assert_allclose(latent, np.arange(1, 11) / 11)
    np.testing.assert_equal(replies, [0, 0, 0, np.nan, np.nan, np.nan, np.nan, 1, 1, 1])
    tied, missing = enjoyment_targets(np.ones(10), np.ones((10, 11)))
    np.testing.assert_allclose(tied, 0.5)
    assert np.isnan(missing).all()
    with pytest.raises(ValueError):
        enjoyment_targets(players, increasing[:, :10])


def test_tipi_reverse_scoring_in_study_feature_order():
    # A maximum positive answer to extraversion plus minimum answer to its reverse.
    responses = np.full((2, 10), 4)
    responses[1, [0, 5]] = [7, 1]
    np.testing.assert_array_equal(score_tipi(responses), [[4] * 5, [4, 4, 7, 4, 4]])
    responses[0, 9] = 0
    with pytest.raises(ValueError):
        score_tipi(responses)


def test_batch_hypernode_and_ttt_orientation():
    ratings = hypernode_skills([([0, 1], [2, 3], 1.0)])
    assert list(ratings.values()) == pytest.approx([0.2, 0.2, -0.2, -0.2])
    unequal = [([0], [1, 2], -1.0)]
    with pytest.raises(ValueError):
        hypernode_skills(unequal)
    assert list(hypernode_skills(unequal, allow_unequal=True).values()) == pytest.approx([1, 1, 1])
    pytest.importorskip("trueskillthroughtime")
    fit = ThroughTime().fit([(0, "a", "b", 1), (2, "a", "c", 0.5)])
    p = fit.expected_score(3, "a", "b")
    assert p > 0.5 and p + fit.expected_score(3, "b", "a") == pytest.approx(1.0)
    assert fit.expected_score(9, "new", "other") == 0.5
    with pytest.raises(ValueError):
        fit.expected_score(0, "a", "b")


@pytest.mark.parametrize("zero_sum", [True, False])
def test_yuksel_first_update(zero_sum):
    teams = [["a"], ["b"]]
    rating = YukselDuel(zero_sum)
    rating.update(teams, 2)
    assert rating.ratings["a"].rating == pytest.approx(2 * 400 / np.log(10))
    assert rating.features(teams) == pytest.approx(4)
    rating.update(teams, 1)
    assert 0 < rating.features(teams) < 4


def test_move_margin_and_interval_rules():
    base = DDElo().update(1500.0, 0.5, [])
    assert base.rating == 1500.0
    assert base.update(1500.0, 0.5, [(True, 0)] * 2).rating == 1520.0
    model = MOVDA(weight=0.0)
    model.update("a", "b", 1, 100, 1)
    assert model.ratings == {"a": 16.0, "b": -16.0}
    adjust = MOVDA().fit_margin(np.arange(10), np.zeros(10), np.tanh(np.arange(10)))
    adjust.update("a", "b", 1, 10)
    assert adjust.ratings["a"] == -adjust.ratings["b"] > 0
    c = Cinder(0, 100, 5, 10)
    a, b = c.profile([0, 20]), c.profile([80, 100])
    assert c.compare(a, a) == (1.0, 0)
    assert c.compare(a, b, 0.1) == (0.0, None)


def test_validation_calibration_and_conditional_absence():
    x = np.arange(20.0)
    for form in ("linear", "rbf"):
        fitted = StackedCalibration(form).fit(x, x - 1)
        np.testing.assert_allclose(fitted.predict(x), x - 1, atol=1e-7)
    churn = OutcomeChurn(1).fit([((), "win", 0), ((), "loss", 1)])
    assert churn.risk((), "win") == 0.25
    assert churn.risk(("draw",), "win") == 0.5


def test_composition_symmetries_and_residual_loss():
    torch.manual_seed(41)
    rosters = torch.tensor([[[1, 2, 3], [4, 5, 6]]])
    for m in (GameAvatarEmbedding(7), NeuralRatingTable(7), NeuralCounterTable(7)):
        assert torch.allclose(m(rosters), -m(rosters.flip(1)), atol=1e-5)
        assert torch.allclose(m(rosters), m(rosters.flip(2)), atol=1e-5)
    m.loss(rosters, torch.ones(1), torch.full((1,), 0.5)).backward()
    assert m.codebook.weight.grad is not None


def test_history_swap_and_masked_choices():
    torch.manual_seed(2)
    model = ProficiencyCongruency(4, 1, roles=2, length=3, width=8).eval()
    current = torch.zeros((1, 2, 2, 2), dtype=torch.long)
    current[:, 0, :, 0] = 1
    past = torch.zeros((1, 2, 2, 3, 5), dtype=torch.long)
    assert torch.allclose(model(current, past), -model(current.flip(1), past.flip(1)), atol=1e-5)
    factors = choice_factors([("a", 0, "x")] * 10 + [("b", 0, "y")] * 10, rank=2)
    for axis in factors:
        assert all(np.min(v) >= 0 for v in axis.values())


def test_panda_context_and_regional_updates_are_distinct():
    m = PandaSkillRating()
    m.update(["a", "b"], ["r", "r"], [90, 10], [False] * 2)
    assert m.score("a", "r") > m.score("b", "r")
    before = m.players["a"].mu
    m.update(["a", "b"], ["r", "s"], [90, 10], [False, True])
    assert m.players["a"].mu == before
    assert m.regions["r"].mu > m.regions["s"].mu


def test_graph_contrast_handles_missing_history_and_team_swaps():
    torch.manual_seed(117)
    graph = torch.eye(5)
    model = GraphContrast(graph, graph, width=4)
    picks = torch.tensor([[[1, 2], [3, 4]]])
    history = torch.zeros((1, 2, 2, 3, 5), dtype=torch.long)
    history[0, 0, 1, 0] = torch.tensor([3, 0, 1, 0, 1])
    model.eval()
    logits, balance, _, dynamic, *_ = model(picks, history)
    flipped = model(picks.flip(1), history.flip(1))
    torch.testing.assert_close(logits, -flipped[0])
    torch.testing.assert_close(balance, flipped[1])
    assert torch.count_nonzero(dynamic[0, 1]) == 0
    model.train()
    model.loss(picks, history, torch.ones(1), torch.zeros(1)).backward()
    assert torch.isfinite(model.posterior.weight.grad).all()
    with pytest.raises(ValueError):
        GraphContrast(graph, graph[1:])


def test_individual_profiles_preserve_slot_order_and_residual_signs():
    model = GhostReconProfiles(7, 3, width=4)
    players = torch.tensor([[[1, 2], [3, 4]]])
    attributes = torch.arange(12.0).reshape(1, 2, 2, 3)
    torch.testing.assert_close(
        model(players, attributes), model(players.flip(2), attributes.flip(2))
    )
    individual = model(players, attributes, individual=True)
    assert individual.shape == players.shape
    torch.testing.assert_close(
        individual.flip(2), model(players.flip(2), attributes.flip(2), individual=True)
    )
    rosters = [([1, 2], [3, 4]), ([1, 4], [3, 2])]
    fitted = TeamPlayerEffect().fit(rosters, [0.25, 0.75], [1, 0])
    assert fitted.difference(([2], [4]), min_games=2) == 1.5
    assert fitted.difference(([4], [2]), min_games=2) == -1.5
    assert fitted.difference(([5], [6])) == 0
    with pytest.raises(ValueError):
        TeamPlayerEffect().fit(rosters, [], [])


def test_context_factors_recover_context_reversals_and_reverse_sides():
    x = np.tile([1.0, -1.0], (48, 1))
    contexts = ["ice", "grass"] * 24
    rating = ContextFactorRating(sweeps=45, burn_in=20, seed=31).fit(x, contexts, [1, 0] * 24)
    queries = ["ice", "grass", "new"]
    p = rating.probabilities(x[:3], queries)
    assert p[0] > 0.9 and p[1] < 0.1
    np.testing.assert_allclose(1 - p, rating.probabilities(-x[:3], queries))
    np.testing.assert_allclose(rating.probabilities(x[:3] * 0, queries), 0.5)


def test_personality_quota_allocates_each_person_once():
    scores = np.array([[1, 1, -1, -1, -1], [-1, -1, 1, 1, 1], [0, 0, 0, 0, 0]])
    kinds = orientation(scores)
    assert kinds.tolist() == ["task", "relationship", "other"]
    pairs, unused = compose_pairs(kinds, [("task", "task"), ("relationship", "task")])
    assert pairs == [(1, 0)]
    assert unused == [2]
    with pytest.raises(ValueError):
        orientation(scores * 0)


def test_network_coordinates_use_symmetric_history_and_handle_outliers():
    model = GeographicLatency([[0, 0], [0, 1], [20, 0]], [2, 2, 3], ms_per_radian=100)
    assert model.predict(0, 1) == pytest.approx(np.radians(1) * 100 + 0.8 * 63.32)
    model.observe(0, 1, 50)
    assert model.predict(1, 0) == 50
    assert model.predict(1, 2) == model.predict(2, 1)
    positions = model.positions.copy()
    model.observe(1, 0, 1200)
    np.testing.assert_allclose(positions, model.positions)
    assert model.predict(0, 1) == 1200
    assert model.predict(0, 0) == 0


def test_skill_target_excludes_same_day_and_partial_horizons():
    dates = ["2024-01-05", "2024-01-05", "2024-01-06", "2024-01-07", "2024-01-08"]
    assert later_record(dates, [1, 1, 0, 0, 1], 2) == [(0, 0.0), (2, 0.5)]
    with pytest.raises(ValueError):
        later_record(dates[::-1], [1] * 5)
