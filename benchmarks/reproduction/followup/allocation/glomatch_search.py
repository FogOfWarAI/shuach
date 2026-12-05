"""Evaluate six-slot search in the released GloMatch basketball environment."""

import argparse
import hashlib
import importlib
import itertools
import json
import sys
import types
from pathlib import Path

import numpy as np
from scipy.special import expit


def environment(root):
    manifest = Path(__file__).resolve().parents[2] / "allocation/glomatch.json"
    for name, digest in json.loads(manifest.read_text())["sha256"].items():
        if hashlib.sha256((root / "data" / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"GloMatch input differs from the pinned release: {name}")
    package = types.ModuleType("glomatch")
    package.__path__ = [str(root)]
    sys.modules["glomatch"] = package
    cfg = importlib.import_module("glomatch.config")
    cfg.data_dir = cfg.model_dir = str(root / "data")
    mod = importlib.import_module("glomatch.sim_env")
    config = dict(
        dataset="ball",
        label="win",
        device="cpu",
        num_players=120,
        team_size=3,
        num_features=19,
        num_classes=1,
    )
    return mod.MMEnv({**config, **cfg.MODEL_CONFIG["lr"]})


def run(root):
    env = environment(root)
    slots = np.arange(6)
    candidates = np.array(list(itertools.permutations(slots)))
    weights = env.model.fc.weight.detach().numpy().reshape(6, 19).astype(float)
    bias = float(env.model.fc.bias.item())
    scores = {}
    max_error = 0.0
    for seed in range(100):
        for method in ("adjacent", "optimal_within_adjacent_six", "optimal_within_shuffled_six"):
            np.random.seed(seed)
            env.reset()
            groups = np.arange(120).reshape(-1, 6)
            if method == "optimal_within_shuffled_six":
                groups = np.random.permutation(120).reshape(-1, 6)
            logits = env.x @ weights.T
            sequence = []
            expected = []
            for group in groups:
                if method == "adjacent":
                    ordered = group[[0, 2, 4, 1, 3, 5]]
                else:
                    possibilities = group[candidates]
                    values = logits[possibilities, slots].sum(1) + bias
                    ordered = possibilities[np.abs(values).argmin()]
                expected.append(abs(expit(logits[ordered, slots].sum() + bias) - 0.5))
                sequence.extend(ordered[[0, 3, 1, 4, 2, 5]])
            assert sorted(sequence) == list(range(120))
            actual = []
            for i, action in enumerate(sequence):
                _, reward, done, _ = env.step(action)
                if i % 6 == 5:
                    actual.append(-float(reward))
            assert done
            max_error = max(max_error, float(np.abs(np.array(actual) - expected).max()))
            scores.setdefault(method, []).append(actual)
    assert max_error < 1e-5
    return dict(
        commit="2f18cc50ce507c3ca2a2b7da40dd8f09ddc6d3b8",
        sha256={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((root / "data").iterdir())
        },
        player_profiles=len(env.data),
        paired_seeds=list(range(100)),
        games_per_arm=2000,
        permutations_per_optimized_game=len(candidates),
        largest_replay_error=max_error,
        mean_abs_margin={k: float(np.mean(v)) for k, v in scores.items()},
        paired_seed_means={k: np.mean(v, axis=1).tolist() for k, v in scores.items()},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("release", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(
        json.dumps(run(args.release.resolve()), indent=2) + "\n", encoding="utf8"
    )
