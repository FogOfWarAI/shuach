# SPDX-License-Identifier: Apache-2.0
"""Render the paired search replay from the committed aggregates, without model dependencies."""

import argparse
import json
from collections import Counter
from pathlib import Path

TASKS = {
    "uci-dota2": "UCI Dota2",
    "neuralac-dota2018": "NAC Dota2018",
    "neuralac-lol": "NAC LoL",
    "overwatch": "Overwatch",
    "dbd-2022": "DBD 2022",
    "dbd-2023": "DBD 2023",
    "future-rating": "Future rating",
}
LABELS = {
    "logistic": "Logistic",
    "lightgbm": "LightGBM",
    "mlp": "MLP",
    "deepsets": "Deep Sets",
    "fm": "FM",
    "neuralac": "NeuralAC",
    "history_deepsets": "History Deep Sets",
    "static_deepsets": "Static Deep Sets",
    "owo_transformer": "OwO Transformer",
    "owo": "OwO",
    "dawn": "DAWN",
    "ordinal": "Ordinal MLP",
    "gru": "GRU",
    "transformer": "Transformer",
    "mmrnet": "MMR-Net",
    "ridge": "Ridge",
}


def direction(bounds):
    low, high = bounds
    return "lower" if high < 0 else "higher" if low > 0 else "includes zero"


def render(records, choices):
    lookup = {(r["dataset"], r["model"]): r for r in records}
    if len(lookup) != len(records) or set(lookup) != {
        (d, m) for d, models in choices.items() for m in models
    }:
        raise ValueError("Require one replay per model and dataset")

    md = [
        "# Real-data paired replay",
        "",
        "The two score columns show the new fits. Scores are test NLL except for future rating, "
        "which uses MAE. Each difference is tuned minus primary. Negative changes favor tuning.",
        "",
        "Intervals use 1,000 paired bootstrap draws. The match column checks both scores and all "
        "interval endpoints for the model against archived numbers with absolute tolerance 1e-10. "
        "The comparison uses unrounded values. A model appears twice when two clustering units "
        "were used.",
        "",
        "[Protocol](decision-audit.md) · [Historical scores and intervals](real-choices.json) · "
        "[Replayed scores and intervals](real-audit.json)",
    ]
    table = [
        r"\begin{center}\small",
        r"\begin{tabular}{@{}lrrrrrr@{}}",
        r"\toprule",
        r"Task & Pairs & Matched & Intervals & Lower & Higher & Changed\\",
        r"\midrule",
    ]
    total = Counter()
    for dataset, label in TASKS.items():
        count = Counter()
        md.extend(
            [
                "",
                "## " + label,
                "",
                "| Model | Cluster | Primary | Tuned | Difference | Archive 95% CI | Replay 95% CI | Match |",
                "|---|---|---:|---:|---:|---:|---:|:---:|",
            ]
        )
        for name in LABELS:
            if name not in choices[dataset]:
                continue
            row = lookup[dataset, name]
            if "missing_seed_pairs" in row:
                missing = ", ".join(map(str, row["missing_seed_pairs"]))
                md.append(
                    f"| {LABELS[name]} | Missing seed pairs {missing} | — | — | — | — | — | — |"
                )
                continue
            first, second = row["replay_scores"]
            count["pairs"] += 1
            count["matched"] += row["numerically_reproduced"]
            match = "Yes" if row["numerically_reproduced"] else "No"
            for unit, past in choices[dataset][name]["intervals"].items():
                current = row["replay_intervals"][unit]["percentile_interval"]
                count["intervals"] += 1
                count[direction(current)] += 1
                count["changed"] += direction(past) != direction(current)
                md.append(
                    f"| {LABELS[name]} | {unit.replace('_', ' ')} | {first:.8f} | {second:.8f} | "
                    f"{second - first:+.8f} | [{past[0]:.8f}, {past[1]:.8f}] | "
                    f"[{current[0]:.8f}, {current[1]:.8f}] | {match} |"
                )
        total.update(count)
        table.append(summary_row(label, count))
    table.extend(
        [
            r"\midrule",
            summary_row("Total", total),
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{center}",
        ]
    )
    return "\n".join(md) + "\n", "\n".join(table) + "\n"


def summary_row(label, count):
    keys = ["pairs", "matched", "intervals", "lower", "higher", "changed"]
    return label + " & " + " & ".join(str(count[key]) for key in keys) + r"\\"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="Folder containing real-audit.json and real-choices.json"
    )
    root = parser.parse_args().directory
    records = json.loads((root / "real-audit.json").read_text(encoding="utf-8"))
    choices = json.loads((root / "real-choices.json").read_text(encoding="utf-8"))
    md, tex = render(records, choices)
    (root / "real-audit.md").write_bytes(md.encode())
    output = root / "technical-report/manuscript/tables/real-audit.tex"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(tex.encode())


if __name__ == "__main__":
    main()
