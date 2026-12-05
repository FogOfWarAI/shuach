# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Shuach contributors

import unittest

import numpy as np
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from gamematch.models.participation import (
    FEATURE_NAMES,
    NextDayParticipation,
    participation_features,
)


class ParticipationTests(unittest.TestCase):
    def test_features_include_only_todays_and_previous_six_counts(self):
        row = participation_features(3, [0, 2, 1, 0, 0, 8])
        np.testing.assert_allclose(row, [np.log(4), 3, np.log(12)])
        np.testing.assert_array_equal(participation_features(1, [0] * 6), [np.log(2), 0, 0])
        for count, history in [(0, [0] * 6), (1, [0] * 5), (1, [-1] + [0] * 5), (1.5, [0] * 6)]:
            with self.subTest(count=count, history=history), self.assertRaises(ValueError):
                participation_features(count, history)

    def test_estimator_scaling_and_predictions_are_frozen_after_fitting(self):
        X = [participation_features(i, [0, 0, 0, 0, i % 2, i]) for i in range(1, 9)]
        model = NextDayParticipation().fit(X, [0, 1, 0, 0, 1, 1, 1, 1])
        own_forecast = model.predict_proba(X[:1])
        unrelated = participation_features(5000, [4000] * 6)
        combined = model.predict_proba([X[0], unrelated])
        self.assertEqual(own_forecast.shape, (1, 2))
        np.testing.assert_allclose(combined[:1], own_forecast)
        np.testing.assert_allclose(combined.sum(axis=1), 1)
        np.testing.assert_allclose(model.pipeline_.named_steps["scale"].mean_, np.mean(X, axis=0))
        np.testing.assert_array_equal(model.classes_, [0, 1])
        self.assertEqual(model.coef_.shape, (1, len(FEATURE_NAMES)))
        thresholded = model.classes_[combined.argmax(axis=1)]
        np.testing.assert_array_equal(model.predict([X[0], unrelated]), thresholded)

    def test_unfitted_cloned_and_invalid_input(self):
        X = [participation_features(1, [0] * 6)] * 2
        model = NextDayParticipation(C=0.75)
        with self.assertRaises(NotFittedError):
            model.predict(X)
        for features, target in [(X, [0, 0]), (X, [0, 2]), ([row[:2] for row in X], [0, 1])]:
            with self.subTest(target=target), self.assertRaises(ValueError):
                model.fit(features, target)
        model.fit(X, [0, 1])
        copy = clone(model)
        self.assertEqual(copy.C, 0.75)
        with self.assertRaises(NotFittedError):
            copy.predict_proba(X)
