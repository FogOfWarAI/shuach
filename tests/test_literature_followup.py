# SPDX-License-Identifier: Apache-2.0
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def table(name):
    with (ROOT / "docs" / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check_evidence(paths):
    for path in paths.split("|"):
        artifact = ROOT / path
        assert artifact.is_file(), path
        if artifact.suffix == ".json":
            assert json.loads(artifact.read_text(encoding="utf-8-sig")), path


def test_followup_covers_both_prior_cohorts_and_agrees_with_live_ledger():
    rows = table("literature-followup.csv")
    ledger = {row["record"]: row for row in table("literature-reproduction.csv")}
    assert Counter(r["previous_outcome"] for r in rows) == {"partial": 49, "blocked": 9}
    required_blocked = {9, 40, 53, 69, 70, 118, 140, 177, 199}
    finished_before_followup = {1, 15, 34, 37, 39, 47, 60, 77, 134, 157, 168, 224}
    ids = [int(r["record"]) for r in rows]
    assert ids == sorted(set(map(int, ledger)) - finished_before_followup)
    assert {
        int(r["record"]) for r in rows if r["previous_outcome"] == "blocked"
    } == required_blocked
    for row in rows:
        original = ledger[row["record"]]
        assert row["title"] == original["title"] and row["outcome"] == original["outcome"]
        assert row["remaining"].strip() and row["what_was_run"].strip()
        assert all(source.startswith("https://") for source in row["source"].split("|"))
        check_evidence(row["evidence"])


def test_adjacent_and_blocked_transfers_have_a_distinct_endpoint_or_an_explicit_gap():
    rows = table("literature-transfers.csv")
    catalog = {r["record"]: r for r in table("literature-coverage.csv")}
    adj = {
        r["record"]
        for r in table("literature-coverage.csv")
        if r["assessment"] == "adjacent_method"
    }
    follow = {r["record"]: r for r in table("literature-followup.csv")}
    blocked = {k for k, r in follow.items() if r["previous_outcome"] == "blocked"}
    assert len(rows) == len(adj | blocked) == len({r["record"] for r in rows})
    assert {r["record"] for r in rows} == adj | blocked
    for row in rows:
        assert row["original_contribution"] and row["limits_or_missing"]
        assert catalog[row["record"]]["followup_transfer_status"] == row["transfer_status"]
        assert catalog[row["record"]]["followup_transfer_evidence"] == row["evidence"]
        if row["record"] in blocked:
            assert row["original_reproduction"] == follow[row["record"]]["outcome"]
        if row["transfer_status"] == "tested_transfer":
            assert row["shuach_task"] and row["comparator"]
            check_evidence(row["evidence"])
        elif row["transfer_status"] == "citation_only":
            assert row["record"] == "53" and not any(
                row[field] for field in ("shuach_task", "comparator", "evidence")
            )
        else:
            assert row["record"] == "191" and row["transfer_status"] == "excluded_no_data"
            assert not any(row[field] for field in ("shuach_task", "comparator", "evidence"))


def test_author_verifier_and_transferred_jump_limits_have_separate_counts():
    rows = {r["record"]: r for r in table("literature-transfers.csv")}
    mario = rows["3"]
    assert mario["original_reproduction"] == "outside_70_paper_audit"
    assert mario["verified_original_component"]
    results = json.loads((ROOT / mario["evidence"]).read_text(encoding="utf8"))["results"]
    for name, (n, author_passed) in {
        "base": (15, 12),
        "modified_level": (85, 63),
        "chunk": (85, 71),
    }.items():
        group = results[name]
        assert (group["files"], group["original_verifier_passed"]) == (n, author_passed)
        tiers = group["tier_by_jump_budget"].values()
        assert sum(t["span_4_success"] for t in tiers) == author_passed
        assert all(t["span_1_success"] <= t["span_2_success"] <= t["span_4_success"] for t in tiers)
    assert rows["191"]["transfer_status"] == "excluded_no_data"


def test_randomized_gate_interval_uses_all_assigned_players():
    rows = {r["record"]: r for r in table("literature-transfers.csv")}
    report = json.loads((ROOT / rows["194"]["evidence"]).read_text(encoding="utf8"))
    trial = report["cookie_cats"]
    assert sum(trial["group_sizes"].values()) == trial["randomized_players"] == 90189
    primary = trial["intention_to_treat"][trial["primary_endpoint"]]
    diff = primary["rate"]["40"] - primary["rate"]["30"]
    assert abs(diff - primary["risk_difference_40_minus_30"]) < 1e-12
    assert primary["wald_95_interval"][0] < diff < primary["wald_95_interval"][1] < 0
