"""Build a verified cache of released DD-Elo player sections from the public file manifest."""

import argparse
import concurrent.futures
import hashlib
import json
import random
import re
import time
from pathlib import Path
from urllib.parse import quote

import requests


def digest(data, entry):
    if "lfs" in entry:
        return hashlib.sha256(data).hexdigest() == entry["lfs"]["oid"]
    return (
        hashlib.sha1(b"blob " + str(len(data)).encode() + bytes(1) + data).hexdigest()
        == entry["oid"]
    )


def fetch(entry, dest):
    path = dest / Path(entry["path"]).name
    if path.exists() and digest(path.read_bytes(), entry):
        return
    url = "https://huggingface.co/datasets/tyzhou-cs/DD-Elo-Data/resolve/main/" + quote(
        entry["path"]
    )
    for attempt in range(12):
        try:
            r = requests.get(url, timeout=(20, 90))
            r.raise_for_status()
            if not digest(r.content, entry):
                raise ValueError("source checksum mismatch: " + entry["path"])
            path.write_bytes(r.content)
            return
        except requests.RequestException as exc:
            if attempt == 11:
                raise
            response = exc.response
            retry = response.headers.get("Retry-After", "") if response is not None else ""
            wait = (
                int(retry)
                if retry.isdigit()
                else (
                    305
                    if response is not None and response.status_code == 429
                    else min(2**attempt, 30)
                )
            )
            time.sleep(wait)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--players", type=int, default=1000)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--fetch-manifest", action="store_true")
    a = p.parse_args()
    if a.fetch_manifest:
        url = "https://huggingface.co/api/datasets/tyzhou-cs/DD-Elo-Data/tree/main/processed?limit=1000"
        entries = []
        while url:
            result = requests.get(url, timeout=90)
            result.raise_for_status()
            entries.extend(result.json())
            url = result.links.get("next", {}).get("url")
        a.manifest.write_text(json.dumps(entries), encoding="utf8")
    by_name = {}
    for entry in json.loads(a.manifest.read_text()):
        match = re.fullmatch(r"processed/(.+)_section\d+\.csv", entry["path"])
        if match:
            by_name.setdefault(match[1], []).append(entry)
    names = sorted(by_name)
    random.Random(20261206).shuffle(names)
    rows = [e for n in names[: a.players] for e in by_name[n]]
    print(
        len(names),
        "available,",
        len(names[: a.players]),
        "chosen,",
        len(rows),
        "sections",
        flush=True,
    )
    a.dest.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(a.workers) as pool:
        for i, _ in enumerate(pool.map(lambda e: fetch(e, a.dest), rows), 1):
            if i % 100 == 0:
                print(i, flush=True)
