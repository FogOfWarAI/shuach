"""Verify the three primary downloads and extract exactly the four roster CSVs."""

import argparse
import io
import json
import zipfile
from pathlib import Path

from gamematch.data.heroes import file_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "data", type=Path, help="Place the three reference.json downloads under data/raw"
    )
    args = parser.parse_args()
    raw, extracted = args.data / "raw", args.data / "extracted"
    records = json.loads(Path(__file__).with_name("reference.json").read_text())["downloads"]
    for record in records:
        if file_hash(raw / record["filename"]) != record["sha256"]:
            raise ValueError(f"Archived digest mismatch: {record['filename']}")

    def write(archive, name, folder):
        destination = extracted / folder / Path(name).name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(archive.read(name))

    with zipfile.ZipFile(raw / "neuralac-main.zip") as nac:
        write(nac, "NAC-main/data/dota2018.csv", "NAC-main/data")
        with zipfile.ZipFile(io.BytesIO(nac.read("NAC-main/data/lol_75W.zip"))) as lol:
            write(lol, "lol_75W.csv", "neuralac-lol")
    with zipfile.ZipFile(raw / "uci-dota2.zip") as uci:
        for name in ("dota2Train.csv", "dota2Test.csv"):
            write(uci, name, "uci-dota2")


if __name__ == "__main__":
    main()
