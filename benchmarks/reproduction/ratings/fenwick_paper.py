"""Recreate Fekete section 5.3 from the pinned author per-hour simulation logs."""

import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from gamematch.matching.fenwick import bucket_gap_risk, empirical_bucket_gap_risk

REVISION = "c3ffbcdc71c4a09a3af685dd042b638019390030"


def evaluate(checkout, scratch, go):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(checkout), *args], text=True).strip()

    if git("rev-parse", "HEAD") != REVISION or git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("expected unmodified pinned author checkout")
    base = checkout / "analysis/out/sim/v2"
    scratch.mkdir(parents=True, exist_ok=True)
    paths = {}
    for mode in ("true", "bucket"):
        inputs = [base / f"grid_{mode}.jsonl", *(base / "sens").glob(f"{mode}_*.jsonl")]
        by_grid = {}
        for source in sorted(inputs):
            dest = scratch / source.name
            shutil.copyfile(source, dest)
            subprocess.run(
                [sys.executable, "-I", str(checkout / "analysis/sim_stats.py"), str(dest)],
                check=True,
                stdout=subprocess.DEVNULL,
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            )
            rows = json.loads(dest.with_name(dest.stem + "_tost.json").read_text())["results"]
            by_grid[dest.stem] = {
                "contrasts": len(rows),
                "equivalent": sum(r["equivalent"] for r in rows),
                "max_excess_bad_pp": max(r["mean_diff_pp"] for r in rows),
            }
        paths[mode] = by_grid
    # Recompute the continuous formula on the published bucket-distance counts.
    tau = 400 * math.log10(0.55 / 0.45)
    errors, empirical = [], []
    histogram = np.load(checkout / "analysis/out/blitz_ratings_hist.npy", allow_pickle=False)[:3500]
    empirical_cache = {}
    for path in (base / "grid_bucket.jsonl", base / "sens/bucket_delta0.jsonl"):
        for line in path.read_text().splitlines():
            record = json.loads(line)
            width = record["params"]["B"]
            counts = record["matches_by_j"]
            if width < 5 or not sum(counts):
                continue
            expected = counts[-1] + sum(
                n * bucket_gap_risk(j, width, tau) for j, n in enumerate(counts[:-1])
            )
            errors.append(100 * abs(sum(record["bad_by_j"]) - expected) / sum(counts))
            measured = float(counts[-1])
            for j, count in enumerate(counts[:-1]):
                if count:
                    if (j, width) not in empirical_cache:
                        empirical_cache[j, width] = empirical_bucket_gap_risk(
                            j, width, tau, histogram
                        )
                    measured += count * empirical_cache[j, width]
            empirical.append(100 * abs(sum(record["bad_by_j"]) - measured) / sum(counts))
    # Independently recompute medians/intervals from 20 published bare-metal repetitions.
    metal = checkout / "results/metal-2026-10-30-full20"
    for name in ("bench", "mixed", "parallel"):
        shutil.copyfile(metal / (name + "_raw.txt"), scratch / (name + "_raw.txt"))
    subprocess.run(
        [sys.executable, "-I", str(checkout / "analysis/bench_parse.py"), str(scratch)],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    with (scratch / "summary_bench.csv").open(newline="") as f:
        latency = {
            r["bench"]: float(r["ns_median"])
            for r in csv.DictReader(f)
            if r["structure"] == "bfi-fenwick-fifo-b1" and r["n"] == "1000000"
        }
    report = {
        "source_revision": REVISION,
        "bootstrap_replicates": 4000,
        "block_hours": 6,
        "margin_pp": 1,
        "equivalence_tests": paths,
        "uniform_geometry": {
            "comparisons": len(errors),
            "mean_absolute_error_pp": float(np.mean(errors)),
            "max_absolute_error_pp": max(errors),
        },
        "empirical_geometry": {
            "mean_absolute_error_pp": float(np.mean(empirical)),
            "max_absolute_error_pp": max(empirical),
        },
        "author_host_medians_ns": latency,
    }
    if go:
        env = {
            **os.environ,
            "GOCACHE": str(scratch / "gocache"),
            "BFI_RATINGS": str(checkout / "data/derived/ratings_sample.txt"),
        }

        def run(args):
            return subprocess.check_output([str(go), *args], cwd=checkout, env=env, text=True)

        report["local_go"] = run(["version"]).strip()
        tests = run(["test", "./pkg/..."])
        report["local_test_packages_passed"] = len(re.findall(r"(?m)^ok\s", tests))
        bench = run(
            [
                "test",
                "-run",
                "^$",
                "-bench",
                "^Benchmark(Rank|RangeCount)$/^n=1000000$/^bfi-fenwick-fifo-b1$",
                "-benchtime",
                "300ms",
                "-count",
                "3",
                "-cpu",
                "1",
                "./bench",
            ]
        )
        samples = {}
        for row in bench.splitlines():
            if row.startswith("Benchmark") and "ns/op" in row:
                fields = row.split()
                samples.setdefault(fields[0].split("/")[0], []).append(
                    float(fields[fields.index("ns/op") - 1])
                )
        if len(samples) != 2:
            raise ValueError("expected both million-ticket microbenchmarks")
        report["local_author_implementation_ns_per_op"] = samples
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkout", "scratch", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--go", type=Path, help="optional Go 1.24.7+ executable")
    a = p.parse_args()
    result = evaluate(a.checkout.resolve(), a.scratch.resolve(), a.go)
    a.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
