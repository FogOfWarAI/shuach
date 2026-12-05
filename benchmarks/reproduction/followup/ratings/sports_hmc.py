"""Run Jerdee and Newman's original PyStan model on released human and animal networks."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout", type=Path)
    p.add_argument("networks", nargs="+")
    p.add_argument("--draws", type=int, default=10000)
    p.add_argument("--chains", type=int, default=4)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    sys.path.insert(0, str(a.checkout.resolve() / "src"))
    import ranking
    from ranking.sampling import depth_and_luck_STAN_string

    report = {
        "stan_model_sha256": hashlib.sha256(depth_and_luck_STAN_string.encode()).hexdigest(),
        "draws_per_chain": a.draws,
        "chains": a.chains,
        "seed": 20261206,
        "networks": [],
    }
    for name in a.networks:
        path = a.checkout / "data/match_lists" / (name + ".txt")
        matches = ranking.read_match_list(str(path))
        draws = ranking.samples(
            matches, num_chains=a.chains, num_samples=a.draws, random_seed=20261206
        )
        result = dict(
            network=name,
            input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            matches=len(path.read_text().splitlines()),
            posterior_draws=len(draws),
        )
        for key in ("alpha", "beta"):
            v = np.asarray(draws[key])
            result[key] = {
                "mean": float(v.mean()),
                "median": float(np.median(v)),
                "q025_q975": np.quantile(v, [0.025, 0.975]).tolist(),
            }
        report["networks"].append(result)
        a.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
