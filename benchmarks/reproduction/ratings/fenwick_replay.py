# SPDX-License-Identifier: Apache-2.0
"""Rebuild the three-day Lichess input and run Fekete's pinned Go simulator.

With the author's repository checked out at REVISION, use the same scratch
directory throughout. Inputs and outputs need several GB of disk space.

    python fenwick_replay.py fetch SCRATCH
    python fenwick_replay.py build AUTHOR_CHECKOUT SCRATCH --go GO_1_24_7
    python fenwick_replay.py extract SCRATCH
    python fenwick_replay.py replay AUTHOR_CHECKOUT SCRATCH fenwick-replay.json

The generated CSV contains timestamps, speed and time controls, and both ratings.
The extractor stops at the first game starting on September 4, following the author CLI.
"""

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from email.parser import Parser
from pathlib import Path

REVISION = "c3ffbcdc71c4a09a3af685dd042b638019390030"
URL = "https://database.lichess.org/standard/lichess_db_standard_rated_2026-09.pgn.zst"
ETAG = '"6ac08d73-6cdeaccb7"'
TOTAL = 29_224_520_887
BLOCK = 8 * 1024**2
EXPECTED_ROWS = 8_954_768
EXPECTED_BLITZ = 4_127_086


def fetch_one(scratch, index):
    dest = scratch / f"prefix-{index}.zst"
    start = index * BLOCK
    end = min(start + BLOCK, TOTAL) - 1
    checksum = dest.with_suffix(".sha256")
    if dest.is_file() and dest.stat().st_size == end - start + 1:
        with dest.open("rb") as data:
            if checksum.is_file():
                if hashlib.file_digest(data, "sha256").hexdigest() == checksum.read_text().strip():
                    return
            else:
                # Early caches preceded checksums. Reject an unflushed zero-filled tail.
                data.seek(-512, os.SEEK_END)
                if data.read() != bytes(512):
                    return
    partial = dest.with_suffix(f".{os.getpid()}.partial")
    response = partial.with_suffix(".headers")
    expected_range = f"bytes {start}-{end}/{TOTAL}"
    subprocess.run(
        [
            "curl",
            "--silent",
            "--show-error",
            "--fail",
            "--location",
            "--retry",
            "8",
            "--retry-all-errors",
            "--retry-delay",
            "3",
            "--connect-timeout",
            "20",
            "--max-time",
            "240",
            "--range",
            f"{start}-{end}",
            "--header",
            "Accept-Encoding: identity",
            "--header",
            f"If-Range: {ETAG}",
            "--dump-header",
            str(response),
            "--output",
            str(partial),
            URL,
        ],
        check=True,
    )
    # After possible redirects, verify the identity and range of the final response.
    final = response.read_text(encoding="latin1").strip().split("\n\n")[-1].splitlines()
    status, headers = final[0], Parser().parsestr("\n".join(final[1:]))
    if (
        not re.match(r"^HTTP/\S+ 206(?: |$)", status)
        or headers.get("Content-Range") != expected_range
        or headers.get("ETag") != ETAG
        or partial.stat().st_size != end - start + 1
    ):
        raise ValueError(f"unexpected source version or incomplete buffered range {index}")
    with partial.open("r+b") as data:
        os.fsync(data.fileno())
        digest = hashlib.file_digest(data, "sha256").hexdigest()
    partial.replace(dest)
    checksum.write_text(digest, encoding="ascii")


def download(scratch, blocks, workers, first):
    scratch.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for completed, _ in enumerate(
            pool.map(lambda i: fetch_one(scratch, i), range(first, blocks)), 1
        ):
            if completed % 16 == 0:
                print(f"{completed} of {blocks - first} verified-size blocks available", flush=True)


def go_environment(scratch):
    paths = {
        name: str((scratch / path).resolve())
        for name, path in (
            ("GOCACHE", "go-cache"),
            ("GOMODCACHE", "go-modules"),
            ("GOPATH", "go-path"),
            ("GOTMPDIR", "go-temp"),
            ("TMP", "go-temp"),
            ("TEMP", "go-temp"),
        )
    }
    for path in paths.values():
        Path(path).mkdir(parents=True, exist_ok=True)
    return {**os.environ, **paths, "GOTOOLCHAIN": "local", "CGO_ENABLED": "0"}


def verify_revision(checkout):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(checkout), *args], text=True).strip()

    if git("rev-parse", "HEAD") != REVISION or git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("expected unmodified c3ffbcdc author checkout")


def binary(scratch, name):
    return (scratch / (name + ".exe" if os.name == "nt" else name)).resolve()


def build(checkout, scratch, go):
    verify_revision(checkout)
    env = go_environment(scratch)
    version = subprocess.check_output([go, "version"], env=env, text=True).strip()
    if "go1.24.7 " not in version:
        raise ValueError(f"expected author's Go 1.24.7, received {version}")
    for name, target in (("lichess", "./tools/lichess"), ("sim", "./cmd/sim")):
        subprocess.run(
            [go, "build", "-trimpath", "-o", str(binary(scratch, name)), target],
            env=env,
            cwd=checkout,
            check=True,
        )
    (scratch / "go-version.txt").write_text(version, encoding="utf8")


def extract(scratch, wait_minutes):
    dest = scratch / "lichess_2026-09_d1-3.csv.gz"
    tmp = dest.with_suffix(".partial")
    err_log = scratch / "extract.log"
    problems = []
    with err_log.open("wb") as stderr:
        with subprocess.Popen(
            [str(binary(scratch, "lichess")), "-until", "2026-09-04T00:00:00Z"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr,
        ) as proc:

            def feed():
                try:
                    for i in range((TOTAL + BLOCK - 1) // BLOCK):
                        prefix = scratch / f"prefix-{i}.zst"
                        deadline = time.monotonic() + 60 * wait_minutes
                        while not prefix.is_file():
                            if proc.poll() is not None:
                                return
                            if time.monotonic() >= deadline:
                                raise RuntimeError(
                                    f"missing compressed block {i}; fetch more ranges"
                                )
                            time.sleep(1)
                        with prefix.open("rb") as f:
                            shutil.copyfileobj(f, proc.stdin, length=1024**2)
                except BrokenPipeError:
                    pass  # The extractor stopped on the first game after the cutoff.
                except Exception as exc:
                    problems.append(exc)
                finally:
                    try:
                        proc.stdin.close()
                    except BrokenPipeError:
                        pass

            sender = threading.Thread(target=feed)
            sender.start()
            sha = hashlib.sha256()
            rows = blitz = 0
            carry = b""
            with (
                tmp.open("wb") as output,
                gzip.GzipFile(
                    filename="", fileobj=output, mode="wb", compresslevel=1, mtime=0
                ) as zipped,
            ):
                while block := proc.stdout.read(1024**2):
                    zipped.write(block)
                    sha.update(block)
                    lines, _, carry = (carry + block).rpartition(b"\n")
                    if lines:
                        rows += lines.count(b"\n") + 1
                        blitz += lines.count(b",blitz,")
            if proc.wait():
                raise RuntimeError(err_log.read_text())
            sender.join()
    if problems:
        raise problems[0]
    log = err_log.read_text()
    match = re.search(r"done: emitted=(\d+) skipped=(\d+) seen=(\d+)", log)
    if (
        carry
        or rows != EXPECTED_ROWS + 1
        or blitz != EXPECTED_BLITZ
        or not match
        or tuple(map(int, match.groups())) != (EXPECTED_ROWS, 0, EXPECTED_ROWS + 1)
    ):
        raise ValueError(f"unexpected source cohort: rows={rows}, blitz={blitz}, log={log}")
    tmp.replace(dest)
    meta = {
        "url": URL,
        "etag": ETAG,
        "compressed_month_bytes": TOTAL,
        "inclusive_utc_start": "2026-09-01T00:00:00Z",
        "exclusive_utc_end": "2026-09-04T00:00:00Z",
        "games": rows - 1,
        "blitz_games": blitz,
        "blitz_arrivals": 2 * blitz,
        "uncompressed_csv_sha256": sha.hexdigest(),
        "skipped_games": 0,
        "source_games_examined": EXPECTED_ROWS + 1,
    }
    (scratch / "cohort.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")


def reference_rows(checkout, sensitivity):
    base = checkout / "analysis/out/sim/v2"
    paths = sorted(base.glob("grid_*.jsonl"))
    if sensitivity:
        paths += sorted((base / "sens").glob("*.jsonl"))
    reference = {}
    for path in paths:
        for line in path.read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            key = tuple(sorted(row["params"].items()))
            if key in reference and reference[key] != row:
                raise ValueError("duplicate parameter set has inconsistent author results")
            reference[key] = row
    return reference


def describe_arrivals(checkout, scratch, source):
    """Run the original distribution script on the reconstructed CSV in its own tree."""
    import numpy as np

    root = scratch / "phase-c"
    analysis = root / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)
    derived = root / "data/derived"
    derived.mkdir(parents=True, exist_ok=True)
    script = analysis / "phase_c.py"
    shutil.copyfile(checkout / "analysis/phase_c.py", script)
    subprocess.run([sys.executable, "-I", str(script), str(source)], check=True)
    output = analysis / "out"
    reference = checkout / "analysis/out"
    observed = json.loads((output / "phase_c.json").read_text())
    stored = json.loads((reference / "phase_c.json").read_text())
    checked = 0
    differences = []

    def compare(value, expected, path):
        nonlocal checked
        if isinstance(expected, dict):
            if value.keys() != expected.keys():
                raise ValueError(f"unexpected descriptive field set: {path}")
            for key, item in expected.items():
                compare(value[key], item, f"{path}/{key}")
        elif isinstance(expected, list):
            if len(value) != len(expected):
                raise ValueError(f"unexpected descriptive vector length: {path}")
            for i, (a, b) in enumerate(zip(value, expected)):
                compare(a, b, f"{path}/{i}")
        else:
            checked += 1
            equal = (
                bool(np.isclose(value, expected, rtol=0, atol=1e-11))
                if isinstance(expected, float)
                else value == expected
            )
            if not equal:
                differences.append({"field": path, "observed": value, "reference": expected})

    compare(observed, stored, "")
    histograms = {
        name: bool(np.array_equal(np.load(output / name), np.load(reference / name)))
        for name in ("blitz_per_min.npy", "blitz_ratings_hist.npy")
    }
    sample_equal = np.array_equal(
        np.loadtxt(derived / "ratings_sample.txt", dtype=int),
        np.loadtxt(checkout / "data/derived/ratings_sample.txt", dtype=int),
    )
    return {
        "descriptive_fields": checked,
        "absolute_float_tolerance": 1e-11,
        "discrepancies": differences,
        "identical_arrays": histograms,
        "identical_million_rating_sample": bool(sample_equal),
        "counts_by_speed": observed["by_speed"],
        "first_utc_unix": observed["t_first"],
        "last_utc_unix": observed["t_last"],
    }


def replay(checkout, scratch, output, workers, widths, sensitivity):
    verify_revision(checkout)
    source = scratch / "lichess_2026-09_d1-3.csv.gz"
    cohort = json.loads((scratch / "cohort.json").read_text())
    distribution = describe_arrivals(checkout, scratch, source)
    refs = reference_rows(checkout, sensitivity)
    batches = {}
    for key in refs:
        p = dict(key)
        if p["B"] in widths:
            group = tuple((k, v) for k, v in key if k != "B")
            batches.setdefault(group, []).append(p["B"])
    folder = scratch / "reruns"
    folder.mkdir(exist_ok=True)

    def simulate(item):
        group, bs = item
        p = dict(group)
        flags = {
            "in": source,
            "shard": p["Shard"],
            "policy": p["Policy"],
            "accept": p["Accept"],
            "k": p["K"],
            "delta0": p["Delta0"],
            "growth": p["Growth"],
            "deltamax": p["DeltaMax"],
            "abandon": p["Abandon"],
            "seed": p["Seed"],
            "b": ",".join(map(str, sorted(bs))),
        }
        key_id = hashlib.sha256(repr(sorted(flags.items())).encode()).hexdigest()[:16]
        path = folder / f"{key_id}.jsonl"
        if not path.exists():
            temporary = path.with_suffix(".partial")
            cmd = [str(binary(scratch, "sim"))]
            for flag, val in flags.items():
                cmd.extend(("-" + flag, str(val)))
            with temporary.open("wb") as out, path.with_suffix(".log").open("wb") as err:
                subprocess.run(
                    cmd, stdout=out, stderr=err, check=True, env={**os.environ, "GOMAXPROCS": "2"}
                )
            temporary.replace(path)
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if len(rows) != len(bs) or {r["params"]["B"] for r in rows} != set(bs):
            raise ValueError(f"incomplete simulator batch {path}")
        return rows

    report = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for rows in pool.map(simulate, batches.items()):
            for actual in rows:
                key = tuple(sorted(actual["params"].items()))
                expected = refs[key]
                differences = [
                    k
                    for k in sorted(actual.keys() | expected.keys())
                    if actual.get(k) != expected.get(k)
                ]
                report.append(
                    {
                        "params": actual["params"],
                        "matches": actual["matches"],
                        "bad_share": actual["bad_share"],
                        "mean_gap": actual["mean_gap"],
                        "wait_p95": actual["wait_p95"],
                        "hourly_blocks": len(actual["blocks"]),
                        "different_fields": differences,
                    }
                )
            print(f"{len(report)} result records compared", flush=True)
    outcome = {
        "author_revision": REVISION,
        "go_version": (scratch / "go-version.txt").read_text().strip(),
        "cohort": cohort,
        "published_distribution_check": distribution,
        "independent_simulations": len(report),
        "all_fields_agree": sum(not row["different_fields"] for row in report),
        "hourly_blocks_compared": sum(row["hourly_blocks"] for row in report),
        "comparison_fields": sorted(next(iter(refs.values()))),
        "results": report,
    }
    output.write_text(json.dumps(outcome, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cmds = cli.add_subparsers(dest="command", required=True)
    fetch = cmds.add_parser("fetch")
    fetch.add_argument("scratch", type=Path)
    fetch.add_argument("--blocks", type=int, default=384)
    fetch.add_argument("--first", type=int, default=0)
    fetch.add_argument("--workers", type=int, default=4)
    compiler = cmds.add_parser("build")
    compiler.add_argument("checkout", type=Path)
    compiler.add_argument("scratch", type=Path)
    compiler.add_argument("--go", default="go")
    extraction = cmds.add_parser("extract")
    extraction.add_argument("scratch", type=Path)
    extraction.add_argument("--wait-minutes", type=float, default=5)
    sim = cmds.add_parser("replay")
    sim.add_argument("checkout", type=Path)
    sim.add_argument("scratch", type=Path)
    sim.add_argument("output", type=Path)
    sim.add_argument("--workers", type=int, default=4)
    sim.add_argument("--widths", default="1,2,5,10,15,20,25,30,35,40,50,75,100,150,200")
    sim.add_argument("--main-grid-only", action="store_true")
    args = cli.parse_args()
    if args.command == "fetch":
        download(args.scratch, args.blocks, args.workers, args.first)
    elif args.command == "build":
        build(args.checkout, args.scratch, args.go)
    elif args.command == "extract":
        extract(args.scratch, args.wait_minutes)
    else:
        replay(
            args.checkout,
            args.scratch,
            args.output,
            args.workers,
            set(map(int, args.widths.split(","))),
            not args.main_grid_only,
        )
