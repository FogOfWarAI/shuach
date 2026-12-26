# SPDX-License-Identifier: Apache-2.0
"""Verify the full synthetic replay and export hierarchical regret intervals."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_decisions import audit

from gamematch.evaluation.binary import binary_metrics
from gamematch.evaluation.decision_intervals import build_decision_confidence, world_lobby_bootstrap

SEEDS = range(5)
REPLICATES = 2500
RNG_SEED = 20261114
CHOICES = Path(__file__).resolve().parents[1] / "benchmarks/matched/decision-choices.json"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def cpu_config(choice):
    return dict(choice, device="cpu") if "device" in choice else dict(choice)


def refit(root, choices, seed):
    """Refit locked validation choices without searching on the test set."""
    from gamematch.tuning.data import load_bundle
    from gamematch.tuning.engine import evaluate, fit, predict_raw
    from gamematch.tuning.search import audit_primary_split, decision_evaluation, reload_model

    for kind, models in choices.items():
        bundle = load_bundle(root, "synthetic-" + kind, seed)
        identity = audit_primary_split(root, bundle, seed)
        task, spec = bundle.task, bundle.specification
        train, valid = bundle.parts["train"], bundle.parts["valid"]
        for name, choice in models.items():
            folder = root / "tuned" / f"{kind}-seed-{seed}" / name
            cfg = cpu_config(choice)
            model, _ = fit(task, name, spec, train, valid, cfg, seed, folder)
            saved = reload_model(folder, task, name, spec, cfg)
            np.testing.assert_allclose(
                predict_raw(saved, valid, task, cfg),
                predict_raw(model, valid, task, cfg),
                atol=1e-6,
                rtol=1e-5,
            )
            result = evaluate(saved, bundle, cfg, folder)
            result.update(decision_evaluation(saved, bundle, cfg, folder))
            result.update(audit=identity, used_configuration=cfg)
            (folder / "result.json").write_text(
                json.dumps(result, allow_nan=False), encoding="utf8"
            )


def check_metrics(folder, data, metrics):
    with np.load(folder / "predictions.npz", allow_pickle=False) as saved:
        for field, key in (("row_id", "row_ids"), ("group_id", "groups"), ("y_true", "labels")):
            np.testing.assert_array_equal(saved[field], data["test_" + key])
        observed = binary_metrics(saved["y_true"], saved["p_positive"])
    for key, value in observed.items():
        np.testing.assert_allclose(value, metrics[key], atol=1e-10, rtol=0)
    return observed["log_loss"]


def check_world(primary, extended):
    for filename in ("data.npz", "decision-environment.npz"):
        with np.load(primary / filename) as baseline, np.load(extended / filename) as other:
            for key in baseline.files:
                np.testing.assert_array_equal(baseline[key], other[key])
    with np.load(primary / "decision-environment.npz") as env:
        if env["lobbies"].shape != (500, 10):
            raise ValueError("Expected 500 ten-player lobbies")
        return dict(env)


def regret(folder, env, tuned):
    with np.load(folder / "decisions.npz") as saved:
        prefix = "" if tuned else "raw_exact_"
        if tuned:
            np.testing.assert_array_equal(saved["lobbies"], env["lobbies"])
        selected = saved[prefix + "selected"]
        if selected.shape != (500,) or np.any((selected < 0) | (selected >= 252)):
            raise ValueError("Invalid candidate selection")
        cost = np.abs(env["true_probability"][np.arange(500), selected] - 0.5)
        values = cost - env["oracle_cost"]
        np.testing.assert_allclose(values, saved[prefix + "regret"], atol=1e-12, rtol=0)
        return values


def summarize(root, choices):
    primary = root / "runs/decisions-v1"
    extended = root / "runs/decisions-convergence-v1"
    result = {}
    for group, path, count in (("primary", primary, 450), ("extended", extended, 90)):
        checks = audit(path)
        if checks["audited_factorial_rows"] != count:
            raise ValueError(f"Incomplete experiment in {path}")
        ci = build_decision_confidence(path, REPLICATES, RNG_SEED)
        for key, expected in (
            ("single_group_intervals", count // 5),
            ("solver_contrasts", count // 15),
        ):
            if len(ci[key]) != expected or any(
                row["world_seeds"] != list(SEEDS) or row["status"] != "estimated" for row in ci[key]
            ):
                raise ValueError(f"Inconsistent world coverage for {key}")
        ci.update(
            audited_factorial_rows=count,
            max_oracle_error=max(w["max_oracle_probability_difference"] for w in checks["worlds"]),
            max_metric_error=max(m["max_absolute_metric_error"] for m in checks["model_checks"]),
        )
        result[group] = ci

    rows = []
    for kind, models in choices.items():
        for name, choice in models.items():
            groups = ["primary", "tuned"] + (["extended"] if name == "neuralac" else [])
            losses, regrets = ({group: [] for group in groups} for _ in range(2))
            for seed in SEEDS:
                world = f"{kind}-seed-{seed}"
                env = check_world(primary / world, extended / world)
                with np.load(primary / world / "data.npz") as data:
                    for group in groups:
                        path = {"primary": primary, "extended": extended, "tuned": root / "tuned"}[
                            group
                        ]
                        folder = path / world / name
                        if group == "tuned":
                            record = read(folder / "result.json")
                            if record["used_configuration"] != cpu_config(choice):
                                raise ValueError(f"Unexpected locked configuration in {folder}")
                            metrics = record["metrics"]
                        else:
                            metrics = read(folder / "metrics.json")["metrics"]["evaluation"]
                        losses[group].append(check_metrics(folder, data, metrics))
                        values = regret(folder, env, group == "tuned")
                        if group == "tuned":
                            np.testing.assert_allclose(
                                values.mean(), record["mean_decision_regret"], atol=1e-12, rtol=0
                            )
                        regrets[group].append(values)
            entry = {"mechanism": kind, "model": name, "test_log_loss_by_seed": losses}
            for group in groups[1:]:
                delta = np.subtract(regrets[group], regrets["primary"])
                entry[group + "_minus_primary"] = world_lobby_bootstrap(delta, REPLICATES, RNG_SEED)
            entry["tuned_raw_exact"] = world_lobby_bootstrap(regrets["tuned"], REPLICATES, RNG_SEED)
            entry["tuned_raw_exact"]["estimand"] = "mean decision regret across worlds"
            rows.append(entry)
    result["raw_exact_comparisons"] = rows
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Workspace containing runs/ and tuned/")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--refit-seed", type=int, choices=SEEDS)
    action.add_argument("--output", type=Path)
    args = parser.parse_args()
    choices = read(CHOICES)
    if args.refit_seed is not None:
        refit(args.root.resolve(), choices, args.refit_seed)
    else:
        result = summarize(args.root.resolve(), choices)
        args.output.write_bytes((json.dumps(result, allow_nan=False, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
