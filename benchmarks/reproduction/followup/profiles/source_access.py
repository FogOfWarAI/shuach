"""Record public archive and index results for hard-to-locate primary materials."""

import argparse
import json
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode

QUERIES = {
    "5": "Beyond Elo: Improving Matchmaking Using the Team Player Effect",
    "33": "Matchmaking Beyond Elo: Why Teams are More Than the Sum of Individual Skill",
    "177": "Keeping Players Engaged in Exergames: A Personality Matchmaking Approach",
    "217": "A Factor-Based Model for Context-Sensitive Skill Rating Systems",
}


def query(url):
    p = subprocess.run(
        [
            "curl",
            "-sSL",
            "--connect-timeout",
            "10",
            "--max-time",
            "35",
            "-w",
            "\n%{http_code}",
            url,
        ],
        capture_output=True,
    )
    data, _, code = p.stdout.rpartition(b"\n")
    try:
        body = json.loads(data)
    except (ValueError, UnicodeDecodeError):
        body = {}
    return int(code or 0), body


def evaluate():
    report = {}
    for record, title in QUERIES.items():
        rows = []
        for index, base, args in [
            (
                "DataCite",
                "https://api.datacite.org/dois",
                {"query": f'titles.title:"{title}"', "page[size]": 5},
            ),
            (
                "GitHub repositories",
                "https://api.github.com/search/repositories",
                {"q": f'"{title}"', "per_page": 5},
            ),
            (
                "OpenAlex publication",
                "https://api.openalex.org/works",
                {"filter": "title.search:" + title, "per_page": 1},
            ),
        ]:
            url = base + "?" + urlencode(args)
            status, body = query(url)
            row = {"index": index, "url": url, "http": status}
            if status == 200 and index == "DataCite" and "meta" in body:
                row["returned_total"] = body["meta"].get("total")
                row["first_ids"] = [o["id"] for o in body["data"]]
            if status == 200 and index == "GitHub repositories" and "items" in body:
                row["returned_total"] = body.get("total_count")
                row["first_ids"] = [o["html_url"] for o in body["items"]]
            if status == 200 and index == "OpenAlex publication" and "results" in body:
                row["returned_total"] = body["meta"].get("count")
                row["oa_urls"] = [o.get("open_access", {}).get("oa_url") for o in body["results"]]
            rows.append(row)
        report[record] = rows
    return {
        "checked_date_hong_kong": datetime.now(timezone(timedelta(hours=8))).date().isoformat(),
        "title_queries": report,
        "additional_primary_records": {
            "5,33": [
                "https://www.wiwi.uni-wuerzburg.de/econai/forschung/",
                "https://arxiv.org/abs/2506.04475",
                "https://zenodo.org/records/13365584",
            ],
            "95": [
                "https://web.archive.org/web/20130929143640/http://halofit.org/resources.php",
                "https://web.archive.org/web/20160611005932id_/http://halofit.org/datasets/complete.zip",
            ],
            "158,177": [
                "https://doi.org/10.22215/etd/2021-14932",
                "https://doi.org/10.1145/3170427.3188455",
                "https://interactivemediainstitute.com/wordpress/wp-content/uploads/2019/04/ARCTT-16.pdf",
            ],
        },
        "coverage": "Repository title searches can miss renamed files and unindexed datasets. HTTP failure leaves availability unverified.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.write_text(json.dumps(evaluate(), indent=2) + "\n", encoding="utf8", newline="\n")
