"""Extract global parameters from complete httpstan JSONL chains without retaining player scores."""

import argparse
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def read_chain(path):
    rows = []
    with gzip.open(path, "rb") as stream:
        for line in stream:
            if b'"topic":"sample","values":{' in line:
                values = json.loads(line)["values"]
                rows.append([values["alpha"], values["beta"], values["divergent__"]])
    return np.asarray(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("network", type=Path)
    p.add_argument("chains", type=Path, nargs=4)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    with ProcessPoolExecutor(3) as pool:
        chains = list(pool.map(read_chain, a.chains))
    if any(c.shape != (10000, 3) for c in chains):
        raise ValueError("expected four complete chains, 10000 retained draws each")
    vals = np.concatenate(chains)
    data = a.network.read_bytes()
    report = {
        "network": a.network.stem,
        "sha256": hashlib.sha256(data).hexdigest(),
        "players": len(set(data.split())),
        "matches": len(data.splitlines()),
        "chains": 4,
        "samples_per_chain": 10000,
        "warmup_per_chain": 1000,
        "divergences": int(vals[:, 2].sum()),
        "seed": 20261206,
    }
    for j, name in enumerate(("alpha", "beta")):
        report[name] = {
            "mean": vals[:, j].mean(),
            "median": np.median(vals[:, j]),
            "q025_q975": np.quantile(vals[:, j], [0.025, 0.975]).tolist(),
            "chain_means": [v[:, j].mean() for v in chains],
        }
    a.output.write_text(json.dumps(report, indent=2) + "\n")
