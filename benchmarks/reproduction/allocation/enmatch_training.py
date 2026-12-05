"""Exercise one complete 80-epoch update in the author's 18-player PPO runner."""

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch


def replay(release):
    code = release.resolve() / "code"
    sys.path.insert(0, str(code))
    # The release uses NumPy's pre-1.24 scalar aliases.
    np.int = int
    np.float = float
    parser = code / "script/strategy/enmatch_v2.py"
    source = parser.read_text(encoding="utf8")
    for old, new in (
        ("while time_step <= max_training_timesteps:", "while time_step < 12:"),
        ("config['device'] = 'cuda'", "config['device'] = 'cpu'"),
        ("torch.autograd.set_detect_anomaly(True)", "torch.autograd.set_detect_anomaly(False)"),
    ):
        if old not in source:
            raise ValueError("upstream runner differs from pinned release")
        source = source.replace(old, new)
    data = code / "dataset/simplematch_18_3_100_100000_linear_opt.csv"
    cfg = {"num_matches": 3, "num_per_team": 3, "sample_file": str(data)}
    from enmatch.nets.enmatch.ppo import PPO

    updates = []
    upstream = PPO.update

    def checked_update(self, *args, **kwargs):
        before = [p.detach().clone() for p in self.policy.parameters()]
        outcome = upstream(self, *args, **kwargs)
        l2 = (
            sum(
                (p.detach() - a).square().sum().item()
                for a, p in zip(before, self.policy.parameters())
            )
            ** 0.5
        )
        updates.append(l2)
        return outcome

    PPO.update = checked_update
    cwd, argv = Path.cwd(), sys.argv
    sample = random.sample

    def sample_legacy(population, k):
        return sample(tuple(population) if isinstance(population, set) else population, k)

    with TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        try:
            random.seed(59)
            random.sample = sample_legacy
            torch.set_num_threads(4)
            torch.manual_seed(59)
            np.random.seed(59)
            os.chdir(tmp)
            sys.argv = [str(parser), str(cfg)]
            exec(
                compile(source, str(parser), "exec"),
                {"__name__": "__main__", "__file__": str(parser)},
            )
        finally:
            random.sample = sample
            PPO.update = upstream
            os.chdir(cwd)
            sys.argv = argv
        logs = {p.name: p.read_text().splitlines() for p in Path(tmp).rglob("*.csv")}
    if len(updates) != 1 or not updates[0] > 0 or not np.isfinite(updates[0]):
        raise RuntimeError("author update did not produce a finite parameter change")
    return {
        "source_sha256": hashlib.sha256(parser.read_bytes()).hexdigest(),
        "device": "cpu",
        "match_steps": 12,
        "batch_size": 32,
        "epochs_per_update": 80,
        "parameter_l2_change": updates,
        "training_logs": logs,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("release", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    args.output.write_text(json.dumps(replay(args.release), indent=2) + "\n", encoding="utf8")
