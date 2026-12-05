"""Check released rating experiment budgets, paired splits, aggregate metrics and artifact links."""

import csv
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def read(name):
    return json.loads((HERE / (name + ".json")).read_text(encoding="utf8"))


def check(condition, text):
    if not condition:
        raise ValueError(text)


def verify():
    ids = {2, 14, 21, 22, 24, 31, 63, 72, 106, 112, 159, 189, 216, 219, 221}
    ledger = ROOT / "docs/literature-followup.csv"
    with ledger.open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if int(r["record"]) in ids]
    check(len(rows) == len(ids) and {int(r["record"]) for r in rows} == ids, "record coverage")
    for row in rows:
        check(all(row.values()), row["record"])
        for path in row["evidence"].split("|"):
            check((ROOT / path).is_file(), path)

    for name, skipped in (("dd-analysis", 48), ("dd-mate-0", 0), ("dd-mate-3000", 0)):
        j = read(name)
        check(len(j["drivers"]) == 3, name)
        for driver in j["drivers"].values():
            check((driver["players"], driver["section_warnings"]) == (1000, skipped), name)
        if "sensitivity" in j:
            check(j["sensitivity"]["ply_rows"] == 2067, name)
    he = read("hidden100")
    errors = he["per_update_errors"]
    check(len(errors) == he["consecutive_updates"] == 100, "CKKS updates")
    check(isfinite(max(errors)) and isclose(fmean(errors), he["mean_abs_error"]), "CKKS mean")
    g = read("gaussian-figures")
    check(len(g["figure3"]) == 5 and all(len(v["rms_errors"]) == 8 for v in g["figure3"]), "Fig 3")
    check(read("rummy-100")["games"] == 3000, "rummy")
    check(read("nba-controls")["test"] == read("nba-cold-start")["test"] == 1132, "NBA holdout")
    arms = read("ffa-series")["arms"]
    check(len(arms) == 8 and all(len(r["runs"]) == 25 for r in arms), "FFA repetitions")
    check(all(rep["minimum_count"] >= 50 for arm in arms for rep in arm["runs"]), "FFA budget")
    check(len(read("human-stan")["networks"]) == 5, "human networks")
    check(
        all(r["posterior_draws"] == 40000 for r in read("animal-stan")["networks"])
        and len(read("animal-stan")["networks"]) == 6,
        "animal posterior",
    )
    check(
        (read("soccer-stan")["chains"], read("soccer-stan")["samples_per_chain"]) == (4, 10000),
        "soccer posterior",
    )
    cv = read("ranking-cv")["networks"]
    check(len(cv) == 12 and all(len(v["seed_metrics"]) == 50 for v in cv), "network splits")
    for name in ("ordinal-grid", "ordinal-original-grid"):
        report = read(name)
        distinct = {(r["game"], r["players"], r["seed"]) for r in report["results"]}
        check(len(distinct) == len(report["results"]) == report["expected_cells"] == 72, name)
        check(all(r["nonzero_test_pairs"] > 0 for r in report["results"]), name)
    kuhn = read("ordinal-kuhn-gpu")
    check(kuhn["epochs"] == 60000 and len(kuhn["results"]) == 3, "Kuhn schedule")
    cpu = read("ordinal-kuhn-check-cpu")
    gpu = read("ordinal-kuhn-check-gpu")
    check(
        cpu["epochs"] == gpu["epochs"] == 120 and cpu["results"] == gpu["results"],
        "Kuhn CPU/GPU controls",
    )
    check(all(r["gradient_relative_l2"] < 1e-5 for r in kuhn["crosschecks"]), "Kuhn gradients")
    cs = read("cs-windows")
    for name in ("CS1", "CS2"):
        windows = [w for w in cs["windows"] if w["series"] == name]
        check(len(windows) == 10 and all(len(w["seeds"]) == 5 for w in windows), name)
        for method in ("elo", "gelo"):
            avg = fmean(s[method]["error_rate"] for w in windows for s in w["seeds"])
            check(isclose(avg, cs[name][method]), "CS:GO mean")
    atp = read("atp-windows")["windows"]
    check(len(atp) == 10 and all(len(w["runs"]) == 5 for w in atp), "ATP windows")
    main = read("maxin-main-grid")["games"]
    ctrl = read("maxin-control-grid")["rows"]
    check(len(main) == 6 and len(ctrl) == 168, "MaxIn transitive games and controls")
    for seeds in main.values():
        check(len(seeds) == 5 and all(len(cells) == 180 for cells in seeds.values()), "MaxIn grid")
    configurations = len(ctrl) + sum(len(next(iter(seeds.values()))) for seeds in main.values())
    check(read("maxin-summary")["configurations"] == configurations == 1248, "MaxIn budget")
    checks = read("maxin-crosscheck")["checks"]
    check(len(checks) == 6 and all(c["max_abs_difference"] < 1e-8 for c in checks), "MaxIn audit")
    interaction = read("maxin-interactions")["rows"]
    check(len({(r["game"], r["method"]) for r in interaction}) == 30, "mElo coverage")
    check(all(len(r["seed_results"]) == 5 for r in interaction + ctrl), "mElo/control seeds")
    svr = read("hypernode-svr")
    check(
        len(svr["results"]) == 9 and svr["sha256"] == read("halo-controls")["data_sha256"],
        "Halo SVR inputs",
    )
    for r in svr["results"]:
        check(len(r["errors"]) == 10 and isclose(fmean(r["errors"]), r["mean"]), "SVR errors")
    doubles = read("tennis-doubles")
    check(sum(doubles["margin_counts"].values()) == doubles["games"] == 3568, "doubles roster")
    for split in doubles["results"]:
        check(len(split["runs"]) == 10 and len(split["mean_error"]) == 4, "doubles arms")
        for method, mean in split["mean_error"].items():
            check(isclose(fmean(r[method] for r in split["runs"]), mean), "doubles errors")
    check(len(read("halo-modes")) == 2 and len(read("weng-tables")["modes"]) == 4, "Halo modes")
    kgs = read("kgs-archive")
    check([kgs["metrics"][s]["games"] for s in ("train", "test")] == [6625, 9218], "KGS splits")
    chess = read("champions")
    check(chess["games"] == 6411 and len(chess["models"]) == 2, "historical chess")
    print("15 rating records verified against run budgets, summaries and evidence paths.")


if __name__ == "__main__":
    verify()
