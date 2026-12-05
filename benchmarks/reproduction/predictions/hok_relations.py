"""Extract directed hero relationships from the public Tencent hero guide."""

import argparse
import hashlib
import json
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bs4 import BeautifulSoup

CATALOG = "https://pvp.qq.com/web201605/js/herolist.json"
DETAIL = "https://pvp.qq.com/web201605/herodetail/{}.shtml"
LABELS = {"最佳搭档": "partner", "压制英雄": "counters", "被压制英雄": "countered_by"}


def fetch(url, cache):
    if not cache.exists():
        contents = subprocess.check_output(
            [
                "curl.exe" if os.name == "nt" else "curl",
                "-sSL",
                "--max-time",
                "35",
                "--retry",
                "2",
                "--write-out",
                "%{http_code}",
                url,
            ]
        )
        status = int(contents[-3:])
        if status in (404, 410):
            raise FileNotFoundError(f"HTTP {status}: {url}")
        if status != 200:
            raise ValueError(f"HTTP {status}: {url}")
        cache.write_bytes(contents[:-3])
    return cache.read_bytes()


def snapshot(folder, date):
    folder.mkdir(parents=True, exist_ok=True)
    raw = fetch(CATALOG, folder / "catalog.json")
    catalog = json.loads(raw.decode("utf-8-sig"))

    def read(info):
        hero = info["ename"]
        try:
            raw = fetch(DETAIL.format(hero), folder / f"{hero}.html")
        except FileNotFoundError:
            return str(hero), None
        text = raw.decode("gb18030", errors="replace")
        soup = BeautifulSoup(text, "html.parser")
        edges = {}
        for section in soup.select(".hero-info-box .hero-info"):
            heading = section.select_one(".hero-f1")
            if heading and heading.get_text(strip=True) in LABELS:
                links = [a.get("href", "") for a in section.select(".hero-relate-list a")]
                edges[LABELS[heading.get_text(strip=True)]] = sorted(
                    {int(m[1]) for link in links if (m := re.search(r"(\d+)\.shtml$", link))}
                    - {hero}
                )
        return str(hero), edges

    with ThreadPoolExecutor(max_workers=4) as pool:
        records = dict(pool.map(read, catalog))
    return {
        "source": DETAIL,
        "catalog": CATALOG,
        "date": date,
        "catalog_sha256": hashlib.sha256(raw).hexdigest(),
        "heroes_examined": len(catalog),
        "unavailable_pages": [hero for hero, edges in records.items() if edges is None],
        "edges": {hero: edges for hero, edges in records.items() if edges is not None},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--date", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(snapshot(args.cache, args.date), separators=(",", ":")) + "\n", encoding="utf-8"
    )
