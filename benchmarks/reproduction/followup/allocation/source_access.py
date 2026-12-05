"""Probe exact work identifiers and public repository discovery for the four blocked studies."""

import argparse
import concurrent.futures
import hashlib
import json
import re
from datetime import date
from pathlib import Path

import requests

WORKS = {
    "9": ("10.1109/TG.2026.3724202", '"Predict-Then-Optimize Matchmaking"'),
    "69": ("10.1145/3637528.3671553", '"MGMatch" matchmaking'),
    "70": ("10.1109/MSMC.2024.3353175", '"PDUMP" matchmaking'),
    "199": ("10.1109/NETGAMES.2017.7991548", '"matchmaking for multiplayer cloud gaming"'),
}

PRIMARY = {
    "9": [
        "https://ieeexplore.ieee.org/document/11656271",
        "https://eurekamag.com/research/110/182/110182472.php",
    ],
    "69": [
        "https://dl.acm.org/doi/pdf/10.1145/3637528.3671553",
        "https://homepages.ecs.vuw.ac.nz/~yimei/ieee-tf-esco/files/esco-tf-webinar-24.pdf",
    ],
    "70": [
        "https://ieeexplore.ieee.org/document/10505066",
        "https://uts.nipissingu.ca/haibinz/",
        "https://uts.nipissingu.ca/haibinz/research/CTS09Zhu.pdf",
    ],
    "199": [
        "https://ieeexplore.ieee.org/document/7991548",
        "https://2017.acmmmsys.org/accepted-paper-list/",
        "https://personal.ntu.edu.sg/asxytang/",
        "https://www3.ntu.edu.sg/home/asxytang/",
        "https://www.proceedings.com/content/035/035501webtoc.pdf",
    ],
}


def fetch(work):
    number, (doi, query) = work
    results = {}
    for name, url, params in (
        ("crossref", "https://api.crossref.org/works/" + doi, {}),
        ("openalex", "https://api.openalex.org/works/https://doi.org/" + doi, {}),
        (
            "semantic_scholar",
            "https://api.semanticscholar.org/graph/v1/paper/DOI:" + doi,
            {"fields": "title,openAccessPdf,url"},
        ),
        ("github", "https://api.github.com/search/repositories", {"q": query, "per_page": 10}),
        (
            "datacite",
            "https://api.datacite.org/dois",
            {"query": f'relatedIdentifiers.relatedIdentifier:"{doi}"', "page[size]": 10},
        ),
    ):
        try:
            r = requests.get(url, params=params, timeout=30)
            result = {"url": r.url, "http": r.status_code}
            if r.ok:
                data = r.json()
                if name == "crossref":
                    w = data["message"]
                    result.update(
                        title=w.get("title"),
                        links=w.get("link", []),
                        relations=w.get("relation", {}),
                    )
                elif name == "openalex":
                    result.update(
                        access=data.get("open_access"),
                        locations=[
                            (location.get("landing_page_url"), location.get("pdf_url"))
                            for location in data.get("locations", [])
                        ],
                    )
                elif name == "semantic_scholar":
                    result.update(title=data.get("title"), pdf=data.get("openAccessPdf"))
                elif name == "github":
                    result.update(
                        matches=data["total_count"],
                        returned=[i["full_name"] for i in data["items"]],
                    )
                else:
                    result.update(
                        matches=data["meta"]["total"], returned=[i["id"] for i in data["data"]]
                    )
            results[name] = result
        except requests.RequestException as ex:
            results[name] = {"url": url, "error": type(ex).__name__}
    direct = []
    for url in PRIMARY[number]:
        try:
            r = requests.get(url, timeout=20)
            row = {"url": url, "final_url": r.url, "http": r.status_code}
            if r.ok:
                if r.content.startswith(b"%PDF"):
                    row.update(
                        kind="pdf",
                        sha256=hashlib.sha256(r.content).hexdigest(),
                        bytes=len(r.content),
                    )
                else:
                    title = re.search(r"<title[^>]*>(.*?)</title>", r.text, flags=re.S | re.I)
                    row.update(
                        kind="html",
                        html_title=" ".join(title.group(1).split()) if title else None,
                        exact_article_title_present=results.get("crossref", {})
                        .get("title", ["!"])[0]
                        .lower()
                        in r.text.lower(),
                    )
            direct.append(row)
        except requests.RequestException as ex:
            direct.append({"url": url, "error": type(ex).__name__})
    results["publisher_conference_author_sources"] = direct
    return number, results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        report = {
            "accessed": date.today().isoformat(),
            "records": dict(pool.map(fetch, WORKS.items())),
        }
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf8", newline="\n"
    )
