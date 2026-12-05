"""Static Elo-RCC folds, using the authors' loaders for raw and averaged labels."""

import argparse
import hashlib
import importlib
import json
import sys
from pathlib import Path

import numpy as np
from elo_rcc import train

GAMES = {
    "rps": (
        "rock_paper_scissors_records",
        "rock_paper_scissors_tabular_record",
        "RockPaperScissorsMatchResultBuffer",
    ),
    "aoe": (
        "aoestats_1v1_random_map_elo_all",
        "age_of_empires_ii_tabular_match_result_buffer",
        "AgeOfEmpiresIIMatchResultBuffer",
    ),
    "combination": (
        "advanced_combination_game_records",
        "advanced_combination_game_tabular_record",
        "AdvancedCombinationGameMatchResultBuffer",
    ),
    "hearthstone": (
        "hearthstone_ranking_gold",
        "hearthstone_tabular_match_result_buffer",
        "HearthstoneMatchResultBuffer",
    ),
}


def evaluate(checkout, folder, game, epochs, capacity, folds):
    sys.path.insert(0, str(checkout / "platform/cgi_drl/data_storage/match_records"))
    prefix, module, cls = GAMES[game]
    loader = getattr(importlib.import_module(module), cls)
    results = []
    for fold in folds:
        ids = {}
        sets = []
        files = []
        for part in ("train", "test"):
            path = folder / f"{prefix}_{fold}_{part}.csv"
            data = loader({"dataset_path": str(path)})

            def indices(values):
                return [ids.setdefault(data.encode_combo(c), len(ids)) for c in values]

            raw = data._result_buffer
            observed = getattr(data, "_average_result_buffer", raw)
            sets.append(
                np.column_stack(
                    (indices(data._combo1_buffer), indices(data._combo2_buffer), raw, observed)
                )
            )
            files.append(hashlib.sha256(path.read_bytes()).hexdigest())
        tr, te = sets
        ratings, logits, counters = train(tr[:, :3].copy(), epochs, fold, capacity, len(ids))
        cat = logits.argmax(axis=1)

        def accuracies(rows):
            a, b = rows[:, :2].astype(int).T
            predicted = 1 / (1 + 10 ** ((ratings[b] - ratings[a]) / 400))

            def strength(p):
                return np.where((p >= 0.499) & (p <= 0.501), 0.5, (p > 0.501).astype(float))

            y = strength(rows[:, 3])
            return {
                "elo_small_k": float(np.mean(strength(predicted) == y)),
                "elo_rcc": float(
                    np.mean(strength(np.clip(predicted + counters[cat[a], cat[b]], 0, 1)) == y)
                ),
            }

        results.append(
            {
                "fold": fold,
                "train_size": len(tr),
                "test_size": len(te),
                "entities": len(ids),
                "train": accuracies(tr),
                "test": accuracies(te),
                "split_sha256": files,
            }
        )
    return {
        "game": game,
        "M": capacity,
        "epochs": epochs,
        "training_source": "https://zenodo.org/records/13383407",
        "folds": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("game", choices=GAMES)
    p.add_argument("--capacity", type=int, default=3)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(
        json.dumps(
            evaluate(args.checkout, args.data, args.game, args.epochs, args.capacity, args.folds),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
