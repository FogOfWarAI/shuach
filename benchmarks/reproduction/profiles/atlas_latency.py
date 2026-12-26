# SPDX-License-Identifier: Apache-2.0
"""Evaluate Htrae on archived RIPE Atlas mesh pings from two fixed time windows."""

import argparse
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from gamematch.matching.network_coordinates import GeographicLatency

API = "https://atlas.ripe.net/api/v2"
TARGETS = {
    937: 7714918,
    1056: 8937123,
    1135: 9333345,
    1154: 10103385,
    1120: 10206810,
    1075: 10275972,
    990: 10404698,
    1070: 10509900,
    1165: 10522189,
    1202: 10548144,
}
SOURCES = (
    6313,
    6317,
    6325,
    6331,
    6334,
    6336,
    6346,
    6349,
    6357,
    6360,
    6366,
    6385,
    6387,
    6390,
    6392,
    6402,
    6410,
    6413,
    6432,
    6439,
    6447,
    6456,
    6476,
    6485,
    6490,
    6493,
    6498,
    6503,
    6507,
    6520,
    6522,
    6533,
    6534,
    6535,
    6540,
    6544,
    6547,
    6550,
    6553,
    6554,
    6561,
    6577,
    6589,
    6601,
    6602,
    6618,
    6635,
    6679,
    6689,
    6737,
    6764,
    6775,
    6790,
    6798,
    7083,
)


def fetch(directory):
    directory.mkdir(parents=True, exist_ok=True)
    sources = ",".join(map(str, SOURCES))
    jobs = [("anchors.json", f"{API}/anchors/?page_size=500")]
    for anchor, measurement in TARGETS.items():
        jobs.append((f"anchor-{anchor}.json", f"{API}/anchors/{anchor}/"))
        for day in (1, 2):
            start = int(datetime(2024, 12, day, 12, tzinfo=timezone.utc).timestamp())
            jobs.append(
                (
                    f"rtt-{anchor}-{day}.json",
                    f"{API}/measurements/{measurement}/results/"
                    f"?start={start}&stop={start + 900}&probe_ids={sources}",
                )
            )

    def download(job):
        name, url = job
        path = directory / name
        if path.exists():
            return
        with urlopen(url, timeout=55) as response:
            raw = response.read()
        json.loads(raw)
        path.write_bytes(raw)

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(download, jobs))
    page = json.loads((directory / "anchors.json").read_bytes())
    remaining = set(SOURCES) - {s["probe"] for s in page["results"]}
    index = 1
    while remaining and page.get("next"):
        index += 1
        name = f"anchors-page-{index}.json"
        download((name, page["next"]))
        page = json.loads((directory / name).read_bytes())
        remaining.difference_update(s["probe"] for s in page["results"])


def candidate_trials(by_source, baseline, model):
    rng = np.random.default_rng(418)
    rows = []
    for n in (2, 5, 8):
        for budget in (1, 2):
            total = feasible = sources = 0
            success = np.zeros(3)
            excess = np.zeros(3)
            for src, observations in sorted(by_source.items()):
                if len(observations) < n:
                    continue
                sources += 1
                dest = np.array(sorted(observations))
                actual = np.array([np.median(observations[j]) for j in dest])
                forecasts = [np.array([m.predict(src, j) for j in dest]) for m in (baseline, model)]
                for _ in range(100):
                    sample = rng.choice(len(dest), size=n, replace=False)
                    best = actual[sample].min()
                    # Shared candidate set. Probing reveals archived test RTT only for selected destinations.
                    choices = [sample[:budget]] + [
                        sample[np.argsort(pred[sample], kind="stable")[:budget]]
                        for pred in forecasts
                    ]
                    chosen = np.array([actual[idx].min() for idx in choices])
                    total += 1
                    feasible += int(best < 75)
                    success += chosen < 75
                    excess += chosen - best
            if total:
                rows.append(
                    {
                        "candidates": n,
                        "probe_budget": budget,
                        "sources": sources,
                        "candidate_sets": total,
                        "sets_with_sub_75ms_option": feasible,
                        "policies": {
                            k: {
                                "fraction_under_75ms": success[i] / total,
                                "fraction_under_75ms_if_feasible": success[i] / feasible
                                if feasible
                                else None,
                                "mean_regret_ms": excess[i] / total,
                            }
                            for i, k in enumerate(("random", "geographic", "htrae"))
                        },
                    }
                )
    return rows


def evaluate(directory, *, selection=False):
    hashes = {}

    def read(name):
        raw = (directory / name).read_bytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    names = ["anchors.json"] + sorted(path.name for path in directory.glob("anchors-page-*.json"))
    metadata = {
        s["probe"]: s for name in names for s in read(name)["results"] if s["probe"] in SOURCES
    }
    if set(SOURCES) - metadata.keys():
        raise ValueError("registry page changed; supply the recorded metadata snapshot")
    events = {1: [], 2: []}
    for target in TARGETS:
        item = read(f"anchor-{target}.json")
        probe = item["probe"]
        metadata[probe] = item
        for day in events:
            for row in read(f"rtt-{target}-{day}.json"):
                src = row["prb_id"]
                if row.get("af") != 4 or src not in SOURCES or src == probe:
                    continue
                rtts = [v["rtt"] for v in row.get("result", []) if v.get("rtt", 0) > 0]
                if rtts:
                    events[day].append((row["timestamp"], src, probe, float(np.median(rtts))))
    idx = {p: i for i, p in enumerate(sorted(metadata))}
    geo = [metadata[p]["geometry"]["coordinates"][::-1] for p in idx]
    networks = [metadata[p]["as_v4"] for p in idx]
    baseline, model = [
        GeographicLatency(geo, networks, ms_per_radian=0.0269 * 3958.8) for _ in range(2)
    ]

    def withheld(a, b):
        u, v = sorted((a, b))
        return (u * 1009 + v) % 4 == 0

    training = 0
    for _, a, b, rtt in sorted(events[1]):
        if not withheld(a, b):
            model.observe(idx[a], idx[b], rtt)
            training += 1
    errors = {"seen": [], "unseen": []}
    by_source = defaultdict(lambda: defaultdict(list))
    for _, a, b, rtt in events[2]:
        i, j = idx[a], idx[b]
        key = "seen" if tuple(sorted((i, j))) in model.history else "unseen"
        errors[key].append([abs(m.predict(i, j) - rtt) for m in (baseline, model)])
        by_source[i][j].append(rtt)
    metrics = {}
    for key, pairs in errors.items():
        if not pairs:
            raise ValueError(f"empty {key} test sample")
        raw = np.asarray(pairs)
        metrics[key] = {
            "test_medians": len(raw),
            "geographic_mae_ms": raw[:, 0].mean(),
            "htrae_mae_ms": raw[:, 1].mean(),
            "geographic_p90_ms": np.quantile(raw[:, 0], 0.9),
            "htrae_p90_ms": np.quantile(raw[:, 1], 0.9),
        }
    regrets = []
    for src, rows in by_source.items():
        if len(rows) < 2:
            continue
        actual = {dest: float(np.median(samples)) for dest, samples in rows.items()}
        best = min(actual.values())
        regrets.append(
            [actual[min(actual, key=lambda j: m.predict(src, j))] - best for m in (baseline, model)]
        )
    mean_regret = np.asarray(regrets).mean(0)
    return {
        **({"candidate_trials": candidate_trials(by_source, baseline, model)} if selection else {}),
        "training_medians": training,
        "distinct_training_edges": len(model.history),
        "destination_selection": {
            "sources_with_multiple_candidates": len(regrets),
            "geographic_mean_regret_ms": mean_regret[0],
            "htrae_mean_regret_ms": mean_regret[1],
        },
        "windows_utc": "2024-12-01 and 2024-12-02 12:00 to 12:15",
        "metrics": metrics,
        "input_sha256": hashes,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--selection", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.fetch:
        fetch(a.data)
    a.output.write_text(
        json.dumps(evaluate(a.data, selection=a.selection), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
