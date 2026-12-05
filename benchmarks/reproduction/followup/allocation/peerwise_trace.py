"""Evaluate the four ULM policies on directly observed January 2008 PeerWise RTTs."""

import argparse
import hashlib
import json
import tarfile
from pathlib import Path

import numpy as np

from gamematch.matching.preferences import latency_groups


def read_trace(path):
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if sha != "19a5fed079ba647454a9793f36c0b9fa16c138e8d30a7ecb147fc3ac62b00da1":
        raise ValueError("PeerWise archive differs from the verified public snapshot")
    with tarfile.open(path, "r:gz") as archive:
        measurements = np.loadtxt(archive.extractfile("pl-dest/pl-dest-latencies"))
        mapped_nodes = sum(1 for _ in archive.extractfile("pl-dest/pl-dest-name-id"))
    # The source stores an upper triangular table for PlanetLab pairs and a
    # rectangular block for web destinations. There are no web-to-web RTTs.
    raw = measurements[measurements[:, 2] > 0]
    source, target = raw[:, :2].astype(int).T
    sites = int(source.max())
    both = target <= sites
    rtt = np.full((sites, sites), np.nan)
    i, j = source[both] - 1, target[both] - 1
    assert np.all(i < j)
    rtt[i, j] = rtt[j, i] = raw[both, 2]
    np.fill_diagonal(rtt, 0)
    return rtt, dict(
        sha256=sha,
        identities=mapped_nodes,
        measurement_rows=len(measurements),
        positive_rtt_rows=len(raw),
        negative_sentinel_rows=int((measurements[:, 2] < 0).sum()),
        planetlab_sites=sites,
        positive_observed_site_pairs=int(both.sum()),
    )


def measured_pool(rtt, rng):
    # Build a clique before drawing users so every comparison uses an actual
    # pair measurement. Random tie-breaking varies pools across repetitions.
    known = np.isfinite(rtt)
    np.fill_diagonal(known, False)
    candidates = np.arange(len(rtt))
    clique = []
    while len(candidates):
        degree = known[np.ix_(candidates, candidates)].sum(axis=1)
        chosen = candidates[(degree + rng.random(len(degree)) * 0.99).argmax()]
        clique.append(chosen)
        candidates = candidates[known[chosen, candidates]]
    return clique


def evaluate(d, groups, mode, rng):
    n = len(d)
    weights = np.ones(groups) if mode == "uniform" else np.exp(-np.arange(groups))
    sizes = rng.choice(np.arange(1, groups + 1), n, p=weights / weights.sum())
    eligible = np.zeros((n, groups), bool)
    for i, k in enumerate(sizes):
        eligible[i, rng.choice(groups, k, replace=False)] = True
    random = [rng.choice(np.flatnonzero(row)) for row in eligible]
    nearest = np.full((n, groups), np.inf)
    for group in range(groups):
        users = np.flatnonzero(eligible[:, group])
        if len(users):
            forced = users[sizes[users] == 1]
            representative = (forced if len(forced) else users)[0]
            nearest[users, group] = d[users, representative]
    policies = {
        "RD": random,
        "NR": nearest.argmin(1),
        "MM": latency_groups(d, eligible),
        "BF": latency_groups(d, eligible, method="boundary_first"),
    }
    results = {}
    for name, ids in policies.items():
        assert eligible[np.arange(n), ids].all()
        ids = np.asarray(ids)
        results[name] = float(d[ids[:, None] == ids[None, :]].max())
    return results


def run(path):
    rtt, meta = read_trace(path)
    grid = sorted({(n, 6) for n in range(10, 61, 10)} | {(60, m) for m in range(2, 7)})
    rng = np.random.default_rng(178)
    results = {}
    sizes = []
    for _ in range(32):
        pool = measured_pool(rtt, rng)
        sizes.append(len(pool))
        ids = rng.choice(pool, 60, replace=False)
        for n, m in grid:
            d = rtt[np.ix_(ids[:n], ids[:n])]
            assert np.isfinite(d).all()
            for mode in ("uniform", "exponential_rate_1"):
                metrics = evaluate(d, m, mode, rng)
                case = results.setdefault(f"{n}_users_{m}_groups_{mode}", {k: [] for k in metrics})
                for k, v in metrics.items():
                    case[k].append(v)
    return dict(
        original_archive="https://web.archive.org/web/20230111042520id_/http://www.cs.umd.edu/~lume/files/pl-dest.tgz",
        trace=meta,
        seed=178,
        repetitions=32,
        paired_configurations=len(results) * 32,
        observed_clique_sizes=sizes,
        mean_max_rtt_ms={
            case: {k: float(np.mean(v)) for k, v in arms.items()} for case, arms in results.items()
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(run(a.archive), indent=2) + "\n", encoding="utf8")
