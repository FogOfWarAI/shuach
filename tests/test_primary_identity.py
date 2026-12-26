# SPDX-License-Identifier: Apache-2.0

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from gamematch.evaluation.comparison import paired_losses
from gamematch.models.skill import make_skill_model
from gamematch.tuning.search import audit_primary_split


class PrimaryIdentityTests(unittest.TestCase):
    def test_primary_identity_rejects_changed_or_missing_metadata(self):
        cases = [
            ("uci-dota2", "binary", "local-full-heroes-v1/uci-dota2/seed-0-logistic", ["group_id"]),
            ("synthetic-additive", "binary", "decisions-v1/additive-seed-0/logistic", ["group_id"]),
            (
                "overwatch",
                "history",
                "overwatch-history-v1/seed-0-history_deepsets",
                ["time", "domain"],
            ),
            (
                "dbd-2022",
                "multiclass",
                "asymmetric-v1/dbd-2022/seed-0-logistic",
                ["player_id", "time"],
            ),
            (
                "future-rating",
                "regression",
                "skill-v1/seed-0-gru",
                ["player_id", "match_id", "time", "current_mu", "target_available_at"],
            ),
        ]
        for name, task, source, fields in cases:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "runs" / source / "predictions.npz"
                path.parent.mkdir(parents=True)
                metadata = {field: np.arange(3) for field in fields}
                rows = np.array(["a", "b", "c"])
                labels = np.array([1, 0, 1])
                if task == "regression":
                    metadata["y_true"] = labels
                part = SimpleNamespace(row_id=rows, metadata=metadata, target=labels)
                bundle = SimpleNamespace(name=name, task=task, parts={"test": part})
                expected = dict(metadata, row_id=rows, y_true=labels)
                np.savez(path, **expected)
                self.assertTrue(audit_primary_split(Path(tmp), bundle, 0)["test_identity_equal"])
                for field in fields:
                    changed = expected.copy()
                    changed[field] = changed[field][::-1]
                    np.savez(path, **changed)
                    with self.assertRaisesRegex(ValueError, field):
                        audit_primary_split(Path(tmp), bundle, 0)
                    del changed[field]
                    np.savez(path, **changed)
                    with self.assertRaisesRegex(ValueError, field):
                        audit_primary_split(Path(tmp), bundle, 0)

    def test_intervals_reject_missing_and_cross_seed_identity_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.npz", Path(tmp) / "b.npz"
            data = dict(row_id=[1, 2], y_true=[2, 3], prediction=[2, 3])
            np.savez(a, **data, current_mu=[1, 2])
            np.savez(b, **data)
            with self.assertRaisesRegex(ValueError, "current_mu"):
                paired_losses([a], [b], "absolute_error")
            np.savez(b, **data, current_mu=[2, 1])
            with self.assertRaisesRegex(ValueError, "current_mu"):
                paired_losses([a, b], [a, b], "absolute_error")

    def test_snapshot_requires_space_for_features_and_lineup(self):
        for width in (0, 1, True):
            with self.assertRaisesRegex(ValueError, "width"):
                make_skill_model("mlp", 6, 12, {"width": width, "layers": 1, "dropout": 0.0})

    def test_snapshot_widths_support_odd_and_even_values(self):
        for kind in ("mlp", "gru"):
            for width in (32, 33):
                cfg = {"width": width, "layers": 1, "dropout": 0.0}
                model = make_skill_model(kind, 6, 12, cfg)
                output = model(
                    torch.randn(2, 12, 6),
                    torch.ones(2, 2, 5, dtype=torch.long),
                    torch.ones(2, 12, dtype=torch.bool),
                )
                self.assertEqual(output.shape, (2,))
                output.sum().backward()
                self.assertTrue(torch.isfinite(model.lineup_projection.weight.grad).all())
