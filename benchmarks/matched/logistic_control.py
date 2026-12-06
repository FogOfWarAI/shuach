"""Refit the deterministic logistic control and fingerprint all three primary splits."""

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from hero_comparison import CONFIG, partition_digest, save

from gamematch.data.heroes import SOURCES, prepare
from gamematch.models.tabular import train_tabular


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--archived-adapter", type=Path, help="Original reference run's data/heroes.py"
    )
    args = parser.parse_args()
    reference = json.loads(Path(__file__).with_name("reference.json").read_text())
    prepare_splits = prepare
    if args.archived_adapter:
        if (
            hashlib.sha256(args.archived_adapter.read_bytes()).hexdigest()
            != reference["archived_hero_adapter_sha256"]
        ):
            raise ValueError("Expected the archived primary data adapter")
        spec = importlib.util.spec_from_file_location(
            "archived_hero_adapter", args.archived_adapter
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        prepare_splits = module.prepare
    for dataset in SOURCES:
        out = args.output / dataset / "logistic"
        out.mkdir(parents=True, exist_ok=True)
        splits, vocab, _ = prepare_splits(dataset, args.data, "final", 0)
        model, data, _ = train_tabular("logistic", splits, vocab, CONFIG, 0, out)
        y = splits["test"].labels
        p = model.predict_proba(data["test"])[:, 1]
        loss = -np.where(y, np.log(p), np.log1p(-p)).mean()
        expected = reference["heroes"][dataset]["logistic"][0]
        if abs(loss - expected) > 1e-7:
            raise ValueError(
                f"Logistic control disagrees with archived {dataset} NLL: {loss} vs {expected}"
            )
        np.save(out / "probabilities.npy", p, allow_pickle=False)
        save(out / "partitions.json", {k: partition_digest(v) for k, v in splits.items()})
        print(dataset, loss, flush=True)


if __name__ == "__main__":
    main()
