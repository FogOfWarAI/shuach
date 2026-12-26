# SPDX-License-Identifier: Apache-2.0
import csv
import json
from collections import Counter
from pathlib import Path


def test_reproduction_audit_covers_original_cohort_and_links_real_evidence():
    root = Path(__file__).resolve().parents[1]

    def read(name):
        with (root / "docs" / name).open(encoding="utf-8-sig", newline="") as source:
            return list(csv.DictReader(source))

    catalog = read("literature-coverage.csv")
    audited = {
        row["record"]: row
        for row in catalog
        if row["assessment"]
        in {
            "component",
            "adapted",
            "needs_verification",
        }
    }
    assert Counter(row["assessment"] for row in audited.values()) == {
        "component": 21,
        "adapted": 47,
        "needs_verification": 2,
    }
    table = read("literature-reproduction.csv")
    assert len(table) == len(audited) == len({row["record"] for row in table})
    assert [int(row["record"]) for row in table] == sorted(map(int, audited))
    for row in table:
        original = audited[row["record"]]
        assert original["title"] == row["title"]
        assert row["previous_assessment"] == original["assessment"]
        assert row["outcome"] == original["reproduction_status"]
        assert row["outcome"] in {"original_protocol", "partial", "blocked", "citation_only"}
        if row["outcome"] == "citation_only":
            assert row["record"] == "53" and not original["implementation"]
            assert not original["experiment"] and row["evidence"] == "docs/papers.md"
        assert row["source"].startswith("https://")
        assert row["what_was_run"].strip() and row["remaining"].strip()
        for path in row["evidence"].split("|"):
            artifact = root / path
            assert artifact.is_file(), (row["record"], path)
            if artifact.suffix == ".json":
                assert json.loads(artifact.read_text(encoding="utf-8-sig"))
