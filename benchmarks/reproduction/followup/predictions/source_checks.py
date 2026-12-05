"""Read public title and DOI indexes for archived research artefacts."""

import argparse
import json
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

PAPERS = {
    40: ("10.1109/CoG64752.2025.11114238", "Permutation-Invariant Multi-Entity Evaluation"),
    53: (
        "10.1117/12.3034800",
        "Enhancing MOBA match outcome predictions by understanding teammates and opponents effects",
    ),
    118: (
        "10.1145/3511808.3557070",
        "QuickSkill Novice Skill Estimation in Online Multiplayer Games",
    ),
    140: (
        "10.1145/3472538.3472579",
        "Using Machine Learning to Predict Game Outcomes Based on Player-Champion Experience in League of Legends",
    ),
}


def probe(job):
    rec, service, url = job
    try:
        r = requests.get(
            url, timeout=20, headers={"User-Agent": "Shuach public literature reproduction"}
        )
        evidence = {"record": rec, "index": service, "url": url, "http_status": r.status_code}
        if r.ok:
            data = r.json()
            if service == "Crossref":
                obj = data["message"]
                evidence.update(
                    title=obj.get("title"),
                    resource=obj.get("resource"),
                    relations=obj.get("relation"),
                    links=obj.get("link", []),
                )
            elif service == "DataCite":
                evidence.update(
                    result_count=data["meta"]["total"],
                    sample_dois=[v["id"] for v in data["data"][:5]],
                )
            else:
                results = data.get("results", [])
                evidence.update(
                    result_count=data.get("meta", {}).get("count"),
                    results=[x.get("id") for x in results[:5]],
                )
        return evidence
    except (ValueError, requests.RequestException) as exc:
        return {"record": rec, "index": service, "url": url, "error": type(exc).__name__}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    jobs = []
    for rec, (doi, title) in PAPERS.items():
        jobs.extend(
            [
                (rec, "Crossref", "https://api.crossref.org/works/" + doi),
                (
                    rec,
                    "DataCite",
                    "https://api.datacite.org/dois?"
                    + urllib.parse.urlencode({"query": f'titles.title:"{title}"', "page[size]": 5}),
                ),
                (
                    rec,
                    "OpenAlex title",
                    "https://api.openalex.org/works?"
                    + urllib.parse.urlencode({"filter": "title.search:" + title, "per_page": 5}),
                ),
            ]
        )
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(probe, jobs))
    a.output.write_text(
        json.dumps({"checked": "2026-12-06", "results": results}, indent=2) + "\n", encoding="utf8"
    )
