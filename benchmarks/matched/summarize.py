"""Audit primary split identities, re-score saved predictions, and render manuscript tables."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from hero_comparison import MODELS, save

from gamematch.data.events import load_overwatch
from gamematch.evaluation.comparison import paired_cluster_bootstrap, per_example_loss

DATASETS = {
    "neuralac-dota2018": "NAC Dota2018",
    "neuralac-lol": "NAC LoL",
    "uci-dota2": "UCI Dota2",
}
LABELS = {
    "deepsets": "Deep Sets",
    "fm": "FM",
    "lightgbm": "LightGBM",
    "logistic": "Logistic",
    "mlp": "MLP",
    "neuralac": "NeuralAC",
    "prior": "Prior",
    "signed_hero": "Signed Hero",
    "set_transformer": "Set Transformer",
    "gae": "GAE",
    "nrt": "NRT",
    "nct": "NCT",
}


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def aggregate(values):
    return {
        "mean": float(np.mean(values)),
        "seed_sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
        "seeds": len(values),
    }


def compare(losses, control, clusters):
    return paired_cluster_bootstrap(
        np.stack(losses) - control, clusters, replicates=2500, seed=20261114
    )


def hero_results(root, reference):
    report = {}
    for dataset in DATASETS:
        directory = root / "heroes" / dataset
        control = root / "controls" / dataset / "logistic"
        manifest = read(directory / "manifest.json")
        if read(control / "partitions.json") != manifest["partition_sha256"]:
            raise ValueError(f"Reference and current split identities differ in {dataset}")
        with np.load(directory / "test.npz") as saved:
            labels, groups, row = saved["y"], saved["group"], saved["row_id"]
        digest = hashlib.sha256()
        for i, g, y in zip(row, groups, labels, strict=True):
            digest.update(f"{i}\t{g}\t{int(y)}\n".encode())
        if digest.hexdigest() != manifest["partition_sha256"]["test"]:
            raise ValueError("Test identities or labels changed")
        control_loss = per_example_loss(
            {"y_true": labels, "p_positive": np.load(control / "probabilities.npy")}
        )
        if not np.isclose(
            control_loss.mean(), reference[dataset]["logistic"][0], atol=1e-7, rtol=0
        ):
            raise ValueError("Logistic reference did not replay")
        table = {name: aggregate(values) for name, values in reference[dataset].items()}
        report[dataset] = {
            "manifest": manifest,
            "models": table,
            "runs": {},
            "against_logistic": {},
        }
        for name in MODELS:
            losses, runs = [], []
            for seed in range(5):
                path = directory / name / str(seed)
                result = read(path / "result.json")
                p = np.load(path / "probabilities.npy")
                loss = per_example_loss({"y_true": labels, "p_positive": p})
                if (result["model"], result["seed"]) != (name, seed) or not np.isclose(
                    loss.mean(), result["metrics"]["log_loss"], atol=1e-10, rtol=0
                ):
                    raise ValueError(f"Cannot verify {dataset}/{name}/{seed}")
                history = result["validation_history"]
                stages = {}
                for stage in dict.fromkeys(entry["stage"] for entry in history):
                    sequence = [entry for entry in history if entry["stage"] == stage]
                    best = min(sequence, key=lambda entry: entry["valid_nll"])
                    stages[stage] = {
                        "epochs": len(sequence),
                        "selected": best["epoch"],
                        "valid_nll": best["valid_nll"],
                    }
                expected = {"nrt": 15, "nct": 15} if name == "nct" else {name: 30}
                if set(stages) != set(expected) or any(
                    stages[k]["epochs"] > cap for k, cap in expected.items()
                ):
                    raise ValueError(f"Training budget mismatch in {name}")
                runs.append(
                    dict(
                        seed=seed,
                        stages=stages,
                        test=result["metrics"],
                        probability_sha256=hashlib.sha256(p.astype("<f4").tobytes()).hexdigest(),
                    )
                )
                losses.append(loss)
            table[name] = aggregate([v.mean() for v in losses])
            report[dataset]["runs"][name] = runs
            report[dataset]["against_logistic"][name] = compare(losses, control_loss, groups)
    return report


def rating_results(root, reference):
    events, source = load_overwatch(root / "data/raw/overwatch.jsonl")
    test = [e for e in events if e.time >= 1589008940.0]
    rows = np.array([e.row_id for e in test])
    labels = np.array([e.outcome for e in test])
    domains = np.array([e.domain for e in test])
    days = np.array([int(e.time // 86400) for e in test])
    table, runs, paired = {}, {}, {}
    protocol = None
    for separate in [False, True]:
        losses = {}
        for name in ["prior", "elo", "trueskill", "openskill", "pie"]:
            if name == "prior" and separate:
                continue
            tag = f"{name}-{'separate' if separate else 'pooled'}"
            runs[tag], losses[name] = [], []
            for seed in range(5) if name == "pie" else [0]:
                path = root / "ratings" / f"{tag}-{seed}"
                result = read(path / "result.json")
                if (result["model"], result["seed"], result["separate"]) != (name, seed, separate):
                    raise ValueError(f"Unexpected rating configuration for {path}")
                if protocol is not None and result["protocol"] != protocol:
                    raise ValueError("Rating protocols differ")
                protocol = result["protocol"]
                with np.load(path / "predictions.npz") as saved:
                    for key, expected in (("row_id", rows), ("y", labels), ("domain", domains)):
                        np.testing.assert_array_equal(saved[key], expected)
                    p = saved["p"]
                loss = per_example_loss({"y_true": labels, "probabilities": p})
                np.testing.assert_allclose(
                    loss.mean(), result["metrics"]["log_loss"], atol=1e-10, rtol=0
                )
                if name != "pie":
                    key = "calibrated_prior-pooled" if name == "prior" else tag
                    np.testing.assert_allclose(loss.mean(), reference[key], atol=1e-7, rtol=0)
                losses[name].append(loss)
                runs[tag].append(
                    dict(
                        seed=seed,
                        test=result["metrics"],
                        probability_sha256=hashlib.sha256(p.astype("<f8").tobytes()).hexdigest(),
                    )
                )
            table[tag] = aggregate([x.mean() for x in losses[name]])
        for control in ("elo", "trueskill", "openskill"):
            tag = f"pie-minus-{control}-{'separate' if separate else 'pooled'}"
            paired[tag] = compare(losses["pie"], losses[control][0], days)
    if protocol["source_sha256"] != source["sha256"]:
        raise ValueError("Rating source changed")
    return dict(protocol=protocol, models=table, runs=runs, paired=paired)


def tex(path, columns, header, rows):
    lines = [
        r"\begin{longtable}{@{}" + columns + "@{}}",
        r"\toprule",
        " & ".join(header) + r"\\",
        r"\midrule\endhead",
        *(" & ".join(row) + r"\\" for row in rows),
        r"\bottomrule",
        r"\end{longtable}",
    ]
    path.write_bytes(("\n".join(lines) + "\n").encode())


def fields(name, model, stats):
    sd = stats["seed_sd"]
    return [
        name,
        model,
        str(stats["seeds"]),
        f"{stats['mean']:.5f}",
        "--" if sd is None else f"{sd:.5f}",
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    ref = read(Path(__file__).with_name("reference.json"))
    heroes = hero_results(args.runs, ref["heroes"])
    ratings = rating_results(args.runs, ref["ratings"])
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    save(out / "results.json", dict(heroes=heroes, ratings=ratings))
    header = ["Dataset", "Model", "Seeds", "Mean NLL", "Seed SD"]
    tex(
        out / "heroes.tex",
        "llrrr",
        header,
        [
            fields(DATASETS[k], LABELS[m], stats)
            for k, data in heroes.items()
            for m, stats in sorted(data["models"].items(), key=lambda item: LABELS[item[0]])
        ],
    )
    rating_labels = {
        "prior": "Calibrated prior",
        "pie": "PIE",
        "elo": "Elo",
        "trueskill": "TrueSkill",
        "openskill": "OpenSkill (PL)",
    }
    lines = [
        "# 同条件离线对比主表",
        "",
        "数值为测试 NLL，越小越好。± 后为五个训练种子的样本标准差。",
        "",
        "## 英雄阵容",
        "",
        "| 模型 | NAC Dota2018 | NAC LoL | UCI Dota2 |",
        "| --- | ---: | ---: | ---: |",
    ]

    def score(stats):
        value = f"{stats['mean']:.5f}"
        return value if stats["seed_sd"] is None else value + f" ± {stats['seed_sd']:.5f}"

    for model in sorted(LABELS, key=LABELS.get):
        values = [score(heroes[k]["models"][model]) for k in DATASETS]
        lines.append("| " + " | ".join([LABELS[model], *values]) + " |")
    lines += [
        "",
        "## Overwatch 玩家评级",
        "",
        "| 模型 | 跨模式共享 | 分模式评级 |",
        "| --- | ---: | ---: |",
    ]
    for name, label in rating_labels.items():
        values = [
            score(ratings["models"][f"{name}-{mode}"])
            if f"{name}-{mode}" in ratings["models"]
            else "—"
            for mode in ("pooled", "separate")
        ]
        lines.append("| " + " | ".join([label, *values]) + " |")
    lines += [
        "",
        "传统评级与校准先验各运行一次。PIE 运行五个种子。"
        "各模型共享同一批测试局，平局参与评分。"
        "[协议与数据](README.md) · [配对差值与区间](paired.tex) · [逐种子指标](results.json)",
    ]
    (out / "results.md").write_bytes(("\n".join(lines) + "\n").encode())
    tex(
        out / "ratings.tex",
        "llrrr",
        header,
        [
            fields("Overwatch", rating_labels[name] + " (" + mode + ")", stats)
            for tag, stats in sorted(ratings["models"].items())
            for name, mode in [tag.split("-")]
        ],
    )
    pairs = [
        (DATASETS[k], LABELS[m], "Logistic", "Roster", r)
        for k, data in heroes.items()
        for m, r in data["against_logistic"].items()
    ]
    for key, r in ratings["paired"].items():
        _, _, control, mode = key.split("-")
        pairs.append(("Overwatch", "PIE (" + mode + ")", rating_labels[control], "Day", r))
    tex(
        out / "paired.tex",
        "llllrr",
        ["Dataset", "Model", "Control", "Cluster", "NLL difference", "95\\% interval"],
        [
            [
                k,
                m,
                c,
                unit,
                f"{r['delta_first_minus_second']:.5f}",
                "[{:.5f}, {:.5f}]".format(*r["percentile_interval"]),
            ]
            for k, m, c, unit, r in pairs
        ],
    )


if __name__ == "__main__":
    main()
