# SPDX-License-Identifier: Apache-2.0
"""Refit locked real-data choices and compare them to paired primary predictions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from gamematch.data.heroes import prepare
from gamematch.evaluation.comparison import (
    load_predictions,
    paired_cluster_bootstrap,
    paired_losses,
    per_example_loss,
)
from gamematch.runner import TrainConfig, fit_one
from gamematch.tuning.data import load_bundle
from gamematch.tuning.engine import evaluate, fit, predict_raw, reload_model
from gamematch.tuning.search import audit_primary_split


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def identity(paths):
    digest = hashlib.sha256()
    for path in paths:
        data = load_predictions(path)
        for key in (
            "row_id",
            "y_true",
            "player_id",
            "group_id",
            "match_id",
            "domain",
            "time",
            "current_mu",
            "target_available_at",
        ):
            if key in data:
                a = np.ascontiguousarray(data[key])
                digest.update(json.dumps([key, a.dtype.str, a.shape]).encode())
                digest.update(a.tobytes())
    return digest.hexdigest()


def paths(root, dataset):
    if dataset.startswith("dbd-"):
        return root / "runs/asymmetric-v1" / dataset
    if dataset == "overwatch":
        return root / "runs/overwatch-history-v1"
    if dataset == "future-rating":
        return root / "runs/skill-v1"
    return root / "runs/local-full-heroes-v1" / dataset


def check_pair(primary, locked, dataset, model, record):
    baseline, tuned = [], []
    for seed in range(record["seeds"]):
        baseline.append(primary / f"seed-{seed}-{model}" / "predictions.npz")
        tuned.append(locked / f"seed-{seed}-{model}" / "predictions.npz")
    metric = "absolute_error" if dataset == "future-rating" else "log_loss"
    differences, data = paired_losses(tuned, baseline, metric)
    scores = [
        float(np.mean([per_example_loss(load_predictions(p), metric).mean() for p in files]))
        for files in [baseline, tuned]
    ]
    intervals = {}
    deviations = list(np.subtract(scores, record["scores"]))
    for unit, expected in record["intervals"].items():
        if unit == "day":
            clusters = data["time"] // 86400
        else:
            clusters = data[
                {"player": "player_id", "match": "match_id", "roster_group": "group_id"}[unit]
            ]
        interval = paired_cluster_bootstrap(
            differences, clusters, replicates=1000, seed=20261114, metric=metric
        )
        for key, expected_count in record["sampling"][unit].items():
            if interval[key] != expected_count:
                raise ValueError(f"Changed sampling units for {dataset}/{model}/{unit}/{key}")
        intervals[unit] = interval
        deviations.extend(np.subtract(interval["percentile_interval"], expected))
    return dict(
        dataset=dataset,
        model=model,
        evaluation_sha256=identity(baseline),
        replay_scores=scores,
        replay_intervals=intervals,
        max_absolute_difference=float(np.max(np.abs(deviations))),
        numerically_reproduced=bool(np.max(np.abs(deviations)) <= 1e-10),
    )


def run(root, dataset, choices, names, device):
    primary = paths(root, dataset)
    locked = root / "locked" / dataset
    bundle = load_bundle(root, dataset)
    train, valid = bundle.parts["train"], bundle.parts["valid"]
    if bundle.task == "binary":
        splits, vocab, _ = prepare(dataset, root / "datasets", "final", 0)
        params = read(Path(__file__).resolve().parents[1] / "benchmarks/local-full-heroes.json")
    for name in names:
        record = choices[dataset][name]
        cfg = record["choice"].copy()
        if "device" in cfg:
            cfg["device"] = device
        for seed in range(record["seeds"]):
            print(dataset, name, seed, flush=True)
            base = primary / f"seed-{seed}-{name}"
            folder = locked / f"seed-{seed}-{name}"
            if folder.exists() or (bundle.task == "binary" and base.exists()):
                raise FileExistsError(f"Use a clean output directory for {dataset}/{name}/{seed}")
            if bundle.task == "binary":
                options = {**params["training"], **params["model_training"].get(name, {})}
                options["device"] = device if not cfg["tabular"] else "cpu"
                fit_one(name, splits, vocab, TrainConfig(**options), seed, base)
            audit_primary_split(root, bundle, seed)
            args = (bundle.task, name, bundle.specification)
            fitted, _ = fit(*args, train, valid, cfg, seed, folder)
            saved = reload_model(folder, *args, cfg)
            np.testing.assert_allclose(
                predict_raw(fitted, valid, bundle.task, cfg),
                predict_raw(saved, valid, bundle.task, cfg),
                atol=1e-6,
                rtol=1e-5,
            )
            evaluate(saved, bundle, cfg, folder)
        values = check_pair(primary, locked, dataset, name, record)
        print(name, values["replay_scores"], values["max_absolute_difference"], flush=True)
        (locked / (name + ".json")).write_bytes(
            (json.dumps(values, allow_nan=False, indent=2) + "\n").encode()
        )


def prepare_baseline(root, family, device):
    """Run the original task runner and expose its resolved config to the tuning adapter."""
    from gamematch.asymmetric_runner import run_asymmetric
    from gamematch.history_runner import run_history
    from gamematch.skill_runner import run_skill

    filename, output, runner = {
        "overwatch": ("local-overwatch-history.json", "overwatch-history-v1", run_history),
        "dbd": ("local-asymmetric.json", "asymmetric-v1", run_asymmetric),
        "future-rating": ("local-skill.json", "skill-v1", run_skill),
    }[family]
    source = Path(__file__).resolve().parents[1] / "benchmarks" / filename
    settings = read(source)
    if "device" in settings["training"]:
        settings["training"]["device"] = device
    config = root / "benchmarks" / filename
    config.parent.mkdir(parents=True, exist_ok=True)
    if config.exists() and read(config) != settings:
        raise ValueError(f"Different baseline settings already present in {config}")
    if not config.exists():
        config.write_bytes((json.dumps(settings, indent=2) + "\n").encode())
    runner(config, root, root / "runs" / output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    reference = Path(__file__).resolve().parents[1] / "benchmarks/matched/real-choices.json"
    choices = read(reference)
    action.add_argument("--baseline", choices=["overwatch", "dbd", "future-rating"])
    action.add_argument("--fit", choices=sorted(choices))
    action.add_argument("--summarize", type=Path)
    parser.add_argument("--models", nargs="+")
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="List missing seed pairs without estimating incomplete cells",
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.baseline:
        if args.models:
            parser.error("Baselines use the original model matrix")
        prepare_baseline(args.root, args.baseline, args.device)
    elif args.fit:
        names = args.models or list(choices[args.fit])
        if set(names) - set(choices[args.fit]):
            parser.error("Choose models with archived validation choices for this dataset")
        if args.fit in {"uci-dota2", "neuralac-dota2018", "neuralac-lol"} and "logistic" in names:
            names = ["logistic"] + [name for name in names if name != "logistic"]
        run(args.root, args.fit, choices, names, args.device)
    else:
        if args.models:
            parser.error("Summaries require every declared model")
        result = []
        for dataset, models in choices.items():
            for model, record in models.items():
                if args.allow_incomplete:
                    missing = [
                        seed
                        for seed in range(record["seeds"])
                        if any(
                            not (base / f"seed-{seed}-{model}" / "predictions.npz").is_file()
                            for base in [paths(args.root, dataset), args.root / "locked" / dataset]
                        )
                    ]
                    if missing:
                        result.append(
                            dict(dataset=dataset, model=model, missing_seed_pairs=missing)
                        )
                        continue
                result.append(
                    check_pair(
                        paths(args.root, dataset),
                        args.root / "locked" / dataset,
                        dataset,
                        model,
                        record,
                    )
                )
        args.summarize.write_bytes((json.dumps(result, allow_nan=False, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
