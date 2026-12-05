"""Fetch and verify the five aggregate CSV shards released by the PUBG data publisher."""

import argparse
import hashlib
import json
import shutil
import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://api.kaggle.com/v1/datasets/download/skihikingkevin/pubg-match-deaths"
CSV_SHA256 = (
    "63d437f51455b32c2dc58f730a5e891dbc38a8b834825ff9beb2306174b77f69",
    "e0ed422fc3dba8025245472cebfbfe093458584562fc32371366ee8295bd1043",
    "4f82464cea87982ebc3f4e5bafbde6bc092c86ca73b58aac71678b8ac0b242c7",
    "4f7b2aa346be2d63252ff3c7d6b37d5aa209d82b69799c5dae420d28cf6d96a1",
    "d061f9aeafdea2ebdd9b534a5f684b8f9a62ddd270a2c0f8034ed6015250519d",
)


def prepare(job):
    root, i = job
    root.mkdir(parents=True, exist_ok=True)
    member = f"agg_match_stats_{i}.csv"
    url = f"{BASE}/aggregate%2F{member}"
    archive = root / f"aggregate{i}.zip"
    if not archive.exists():
        partial = archive.with_suffix(".zip.partial")
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                "--retry-all-errors",
                "--connect-timeout",
                "30",
                "--max-time",
                "1800",
                "-C",
                "-",
                url,
                "-o",
                str(partial),
            ],
            check=True,
        )
        with zipfile.ZipFile(partial) as z:
            if z.testzip() is not None:
                raise ValueError(f"bad zip member in shard {i}")
        partial.replace(archive)
    csv = root / member
    with zipfile.ZipFile(archive) as z:
        entries = [e for e in z.infolist() if Path(e.filename).name == member]
        if len(entries) != 1:
            raise ValueError(f"expected one {member}")
        entry = entries[0]
        if not csv.is_file() or csv.stat().st_size != entry.file_size:
            tmp = csv.with_suffix(".csv.partial")
            with z.open(entry) as src, tmp.open("wb") as out:
                shutil.copyfileobj(src, out, length=4 * 1024 * 1024)
            tmp.replace(csv)
    with csv.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != CSV_SHA256[i]:
            raise ValueError(f"unexpected contents of shard {i}")
        return {
            "shard": i,
            "source": url,
            "rows_file_bytes": entry.file_size,
            "crc32": f"{entry.CRC:08x}",
            "csv_sha256": digest,
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--shards", nargs="+", type=int, choices=range(5), default=list(range(5)))
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(prepare, [(args.cache, i) for i in args.shards]):
            (args.cache / f"manifest-{result['shard']}.json").write_text(
                json.dumps(result, indent=2) + "\n", encoding="utf8"
            )
            print("verified", result["shard"], result["csv_sha256"], flush=True)
