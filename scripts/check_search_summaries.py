# SPDX-License-Identifier: Apache-2.0
"""Check historical search summaries, explicitly separating unrecoverable endpoints."""

import argparse
import json
from pathlib import Path

import numpy as np


def check_history(report, research):
    results = []
    for group in report["groups"]:
        for row in group["rows"]:
            if not row["tuned"]:
                continue
            details = row["details"]
            selection = research / details["folder"] / "selection.json"
            locked = json.loads(selection.read_text(encoding="utf8"))
            if locked != details["selection"] or locked["test_used"] is not False:
                raise ValueError(f"Unverified selection: {selection}")
            values = details["values"]
            np.testing.assert_allclose(np.mean(values), row["after"], rtol=0, atol=1e-12)
            if len(values) > 1:
                np.testing.assert_allclose(
                    np.std(values, ddof=1), row["after_sd"], rtol=0, atol=1e-12
                )
            comparisons = []
            for item in row["intervals"]:
                world = item["unit"] == "world"
                field = "world_differences" if world else "paired_seed_mean_differences"
                differences = np.asarray(item[field], dtype=float)
                if differences.shape != (len(values),) or not np.isfinite(differences).all():
                    raise ValueError("Missing or invalid per-seed differences")
                estimate = differences.mean()
                np.testing.assert_allclose(
                    [item["delta_first_minus_second"], row["delta"]], estimate, rtol=0, atol=1e-12
                )
                comparison = {"unit": item["unit"], "paired_mean": float(estimate)}
                if world:
                    # Recreate the original world-only design, separate from the replay.
                    rng = np.random.default_rng(20261114)
                    samples = differences[rng.integers(len(values), size=(10000, len(values)))]
                    ci = np.quantile(samples.mean(1), [0.025, 0.975])
                    np.testing.assert_allclose(ci, item["percentile_interval"], rtol=0, atol=1e-14)
                    comparison["recomputed_world_interval"] = ci.tolist()
                else:
                    comparison["missing_for_interval"] = (
                        "original paired per-row losses and cluster IDs"
                    )
                comparisons.append(comparison)
            results.append(
                {
                    "dataset": group["dataset"],
                    "model": row["model"],
                    "fits": len(values),
                    "checked_mean": row["after"],
                    "comparisons": comparisons,
                }
            )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("research", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = check_history(json.loads(args.report.read_text(encoding="utf8")), args.research)
    args.output.write_bytes((json.dumps(results, indent=2, allow_nan=False) + "\n").encode())


if __name__ == "__main__":
    main()
