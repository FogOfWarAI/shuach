# SPDX-License-Identifier: Apache-2.0
"""Keep technical-report aggregates aligned with the complete replay matrix."""

import json
import runpy
import unittest
from pathlib import Path

import numpy as np


def read(name):
    path = Path(__file__).resolve().parents[1] / "benchmarks/matched" / name
    return json.loads(path.read_text(encoding="utf-8"))


class ReplayEvidenceTests(unittest.TestCase):
    def check_interval(self, row, seeds, replicates):
        self.assertEqual(row["replicates"], replicates)
        self.assertEqual(row["bootstrap_seed"], 20261114)
        self.assertEqual(row["n_seed_pairs"], seeds)
        self.assertEqual(row["interval_level"], 0.95)
        low, high = row["percentile_interval"]
        self.assertTrue(np.isfinite([low, high]).all())
        self.assertLessEqual(low, high)
        differences = row["paired_seed_mean_differences"]
        self.assertEqual(len(differences), seeds)
        self.assertAlmostEqual(row["delta_first_minus_second"], np.mean(differences), places=12)

    def test_real_comparisons_cover_each_historical_sampling_unit(self):
        choices = read("real-choices.json")
        rows = read("real-audit.json")
        expected = {
            (row["dataset"], row["model"]): row
            for row in read("search-audit.json")
            if not row["dataset"].startswith("synthetic-")
        }
        self.assertEqual(len(rows), len(expected))
        self.assertEqual(len(rows), 36)
        for row in rows:
            if row["dataset"] in {"dbd-2022", "dbd-2023", "future-rating"}:
                self.assertIn("replay_scores", row)
        units = 0
        for row in rows:
            key = row["dataset"], row["model"]
            old = expected.pop(key)
            record = choices[key[0]][key[1]]
            if "missing_seed_pairs" in row:
                missing = row["missing_seed_pairs"]
                self.assertTrue(missing)
                self.assertTrue(set(missing) <= set(range(old["fits"])))
                self.assertNotIn("replay_scores", row)
                self.assertNotIn("replay_intervals", row)
                units += len(old["comparisons"])
                continue
            before, after = row["replay_scores"]
            self.assertEqual(len(row["evaluation_sha256"]), 64)
            self.assertEqual(record["seeds"], old["fits"])
            self.assertAlmostEqual(record["scores"][1], old["checked_mean"], places=12)
            self.assertEqual(set(row["replay_intervals"]), {c["unit"] for c in old["comparisons"]})
            errors = list(np.subtract([before, after], record["scores"]))
            for unit, interval in row["replay_intervals"].items():
                self.check_interval(interval, old["fits"], 1000)
                self.assertAlmostEqual(
                    interval["delta_first_minus_second"], after - before, places=12
                )
                for name, count in record["sampling"][unit].items():
                    self.assertEqual(interval[name], count)
                errors.extend(
                    np.subtract(interval["percentile_interval"], record["intervals"][unit])
                )
                units += 1
            distance = float(np.max(np.abs(errors)))
            self.assertAlmostEqual(row["max_absolute_difference"], distance, places=12)
            self.assertEqual(row["numerically_reproduced"], distance <= 1e-10)
        self.assertFalse(expected)
        self.assertEqual(units, 49)

    def test_published_tables_match_replay_data(self):
        root = Path(__file__).resolve().parents[1]
        folder = root / "benchmarks/matched"
        render = runpy.run_path(str(root / "scripts/render_search_replay.py"))["render"]
        md, tex = render(read("real-audit.json"), read("real-choices.json"))
        self.assertEqual(md, (folder / "real-audit.md").read_text(encoding="utf-8"))
        table = folder / "technical-report/manuscript/tables/real-audit.tex"
        self.assertEqual(tex, table.read_text(encoding="utf-8"))

    def test_synthetic_solver_differences_retain_within_world_pairing(self):
        result = read("decision-audit.json")
        count = 0
        for key, size in (("primary", 90), ("extended", 18)):
            study = result[key]
            self.assertEqual(study["audited_factorial_rows"], 5 * size)
            cells = {}
            for row in study["single_group_intervals"]:
                self.check_interval(row, 5, 2500)
                self.assertEqual(row["world_seeds"], list(range(5)))
                cells[tuple(row["identity"])] = np.array(row["paired_seed_mean_differences"])
                count += 1
            self.assertEqual(len(cells), size)
            self.assertEqual(len(study["solver_contrasts"]), size // 3)
            for row in study["solver_contrasts"]:
                self.check_interval(row, 5, 2500)
                key = tuple(row["identity"])
                np.testing.assert_allclose(
                    row["paired_seed_mean_differences"],
                    cells[key + ("exact",)] - cells[key + ("random",)],
                    rtol=0,
                    atol=1e-12,
                )
                count += 1
        for row in result["raw_exact_comparisons"]:
            for key in ["tuned_raw_exact", "tuned_minus_primary"] + (
                ["extended_minus_primary"] if row["model"] == "neuralac" else []
            ):
                self.check_interval(row[key], 5, 2500)
                count += 1
        self.assertEqual(count, 166)
