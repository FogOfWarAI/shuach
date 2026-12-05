"""Run a configurable number of 80-epoch updates in the author's 18-player PPO runner."""

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch


def replay(release, *, update_count=1, device="cpu"):
    if update_count < 1 or device not in ("cpu", "cuda"):
        raise ValueError("choose a positive update count and a supported device")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA training requires an available CUDA device")
    code = release.resolve() / "code"
    sys.path.insert(0, str(code))
    # The release uses NumPy's pre-1.24 scalar aliases.
    np.int = int
    np.float = float
    parser = code / "script/strategy/enmatch_v2.py"
    runner_hash = hashlib.sha256(parser.read_bytes()).hexdigest()
    if runner_hash != "57c0863e1a3c8f7ed4b3ad1761edd8c167eea26e9ea03d6f42291d4bcf97c81e":
        raise ValueError("training runner differs from the EnMatch reference release")
    source = parser.read_text(encoding="utf8")
    for old, new in (
        ("while time_step <= max_training_timesteps:", f"while time_step < {12 * update_count}:"),
        ("config['device'] = 'cuda'", f"config['device'] = '{device}'"),
        ("torch.autograd.set_detect_anomaly(True)", "torch.autograd.set_detect_anomaly(False)"),
    ):
        if old not in source:
            raise ValueError("upstream runner differs from pinned release")
        source = source.replace(old, new)
    data = code / "dataset/simplematch_18_3_100_100000_linear_opt.csv"
    cfg = {"num_matches": 3, "num_per_team": 3, "sample_file": str(data)}
    from enmatch.nets.enmatch import ppo

    PPO = ppo.PPO

    updates = []
    rollout_rewards = []
    durations = []
    upstream = PPO.update

    def checked_update(self, *args, **kwargs):
        before = [p.detach().clone() for p in self.policy.parameters()]
        rollout_rewards.append(float(np.mean(self.buffer.rewards)))
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        outcome = upstream(self, *args, **kwargs)
        if device == "cuda":
            torch.cuda.synchronize()
            durations.append(time.perf_counter() - start)
        l2 = (
            sum(
                (p.detach() - a).square().sum().item()
                for a, p in zip(before, self.policy.parameters())
            )
            ** 0.5
        )
        updates.append(l2)
        return outcome

    previous_device = ppo.device
    ppo.device = torch.device(device)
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
            ppo.device = previous_device
            os.chdir(cwd)
            sys.argv = argv
        logs = {p.name: p.read_text().splitlines() for p in Path(tmp).rglob("*.csv")}
    if len(updates) != update_count or not all(np.isfinite(x) and x > 0 for x in updates):
        raise RuntimeError("author update did not produce a finite parameter change")
    result = {
        "source_sha256": runner_hash,
        "device": device,
        "match_steps": 12 * update_count,
        "batch_size": 32,
        "epochs_per_update": 80,
        "parameter_l2_change": updates,
        "mean_rollout_reward_by_update": rollout_rewards,
        "training_logs": logs,
    }
    if device == "cuda":
        result.update(
            gpu_name=torch.cuda.get_device_name(),
            torch_version=torch.__version__,
            update_wall_seconds=durations,
            peak_gpu_bytes=torch.cuda.max_memory_allocated(),
        )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("release", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--updates", type=int, default=1)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = cli.parse_args()
    result = replay(args.release, update_count=args.updates, device=args.device)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
