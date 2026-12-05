"""Recover 2016 primary champion classes from Riot's contemporary published list."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from bs4 import BeautifulSoup

SOURCE = "https://www.surrenderat20.net/2016/06/red-post-collection-nidalee-bundle.html?m=0"
SUBCLASSES = {
    "Tanks": ("Vanguards", "Wardens"),
    "Fighters": ("Juggernauts", "Divers"),
    "Slayers": ("Assassins", "Skirmishers"),
    "Mages": ("Burst Mages", "Battle Mages", "Artillery"),
    "Controllers": ("Enchanters", "Disruptors"),
    "Marksmen": ("Marksmen",),
    "Unique Playstyles": ("Unique Playstyles",),
}
COUNTS = {
    "Controllers": 17,
    "Fighters": 27,
    "Mages": 23,
    "Marksmen": 21,
    "Slayers": 19,
    "Tanks": 20,
    "Unique Playstyles": 6,
}


def build(path, roster):
    section = BeautifulSoup(path.read_bytes(), "html.parser")

    def norm(v):
        return re.sub("[^a-z]", "", v.lower())

    ids = {
        norm(v["name"]): int(v["key"])
        for v in json.loads(roster.read_text(encoding="utf8"))["data"].values()
    }
    # Champion introductions after the June list and before patch 6.22.
    result = {ids["ivern"]: "Controllers", ids["kled"]: "Fighters"}
    for group, headings in SUBCLASSES.items():
        for heading in headings:
            header = section.find("li", string=lambda x: x and x.strip() == heading)
            for item in header.find_next_sibling("ul").find_all("li"):
                name = norm(item.get_text(strip=True).split("(")[0])
                if name == "megagnar":
                    # Gnar's transformed form is separately listed under Tanks.
                    continue
                id_ = ids["jarvaniv" if name == "jarvan" else name]
                if id_ in result:
                    raise ValueError("duplicate champion")
                result[id_] = group
    if set(result) != set(ids.values()) or Counter(result.values()) != COUNTS:
        raise ValueError("roster or paper's class margins mismatch")
    return {
        "source": SOURCE,
        "counts": COUNTS,
        "primary_class_by_riot_id": dict(sorted(result.items())),
        "assignments": "First-listed primary subclass; base-form Gnar is a marksman. Kled (fighter) and Ivern (controller) postdate the June list. Counts independently match all seven margins in NICE; individual author assignments were not released.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for s in ("html", "roster", "output"):
        p.add_argument(s, type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(build(a.html, a.roster), indent=2) + "\n", encoding="utf8")
