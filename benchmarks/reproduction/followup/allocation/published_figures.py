"""Recover plotted quantities from original papers and the identified match record."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import fitz
import numpy as np
from PIL import Image


def cinder(pdf):
    with fitz.open(pdf) as doc:
        # Both Ruzicka examples plot two solid intervals; their ratio is affine invariant.
        bars = [
            x["rect"]
            for x in doc[4].get_drawings()
            if x["fill"] in ((0, 0, 1), (1, 0, 0)) and x["rect"].width > 30
        ]
        ratios = []
        for a, b in (bars[:2], bars[2:]):
            ratios.append((min(a.x1, b.x1) - max(a.x0, b.x0)) / (max(a.x1, b.x1) - min(a.x0, b.x0)))
        page = doc[7]
        bars = [
            x["rect"]
            for x in page.get_drawings()
            if x["fill"] and np.allclose(x["fill"], [31 / 255, 119 / 255, 180 / 255])
        ]
        assert len(bars) == 100 and all(b.width > 0 for b in bars)
        grid = [
            x["rect"]
            for x in page.get_drawings()
            if x["type"] == "s" and x["color"] and 0.68 < x["color"][0] < 0.70
        ]
        xticks = sorted(g.x0 for g in grid if g.width < 0.01)
        yticks = sorted((g.y0 for g in grid if g.height < 0.01), reverse=True)
        # Axis labels 0,20,...,80 (x) and 0,1,...,4 times 1e6 (y).
        assert len(xticks) == 5 and len(yticks) == 5
        xunit = np.mean(np.diff(xticks)) / 20
        yunit = -np.mean(np.diff(yticks)) / 1e6
        centers = np.array([(b.x0 + b.x1) / 2 - xticks[0] for b in bars]) / xunit
        counts = np.array([b.height for b in bars]) / yunit
        return dict(
            figures_11_12=dict(printed=[0.8796, 0.0684], recovered_overlap=ratios),
            figure14=dict(
                estimated_bin_centers=centers.tolist(),
                estimated_frequencies=np.rint(counts).astype(int).tolist(),
                estimated_total=round(counts.sum()),
                modal_bin_center=float(centers[counts.argmax()]),
                estimated_mean=float(np.average(centers, weights=counts)),
            ),
        )


def ranked(pdf):
    with fitz.open(pdf) as doc:
        chart = doc.extract_image(doc[5].get_images()[0][0])["image"]
    rgb = np.asarray(Image.open(io.BytesIO(chart)).convert("RGB"))
    # Horizontal major gridlines correspond to 0..500 seconds. In each box
    # the two outer edges and the median span the full central box width.
    grid = np.flatnonzero(rgb[20:563, 75, 0] < 230) + 20
    lines = [int(np.rint(a.mean())) for a in np.split(grid, np.where(np.diff(grid) > 1)[0] + 1)]
    assert len(lines) == 6
    pixel_seconds = 500 / (lines[-1] - lines[0])
    groups = []
    for name, cx in zip(
        ("bronze", "silver", "gold", "platinum", "diamond", "crimson", "iridescent"),
        np.linspace(152, 1155, 7),
    ):
        pixels = rgb[30:555, int(cx) - 52 : int(cx) + 53]
        dark = (pixels.max(2) < 165).mean(1) > 0.9
        y = np.flatnonzero(dark) + 30
        edges = [float(a.mean()) for a in np.split(y, np.where(np.diff(y) > 1)[0] + 1) if len(a)]
        assert len(edges) == 3, (name, edges)
        groups.append(
            dict(
                rank=name,
                q25_median_q75_seconds=[
                    round((lines[-1] - v) * pixel_seconds, 1) for v in reversed(edges)
                ],
            )
        )
    return dict(
        figure=2,
        unit="seconds as labeled on axis",
        source_pixel_size=list(rgb.shape[:2]),
        seconds_per_vertical_pixel=pixel_seconds,
        values=groups,
    )


def match(file):
    m = json.loads(file.read_bytes())
    assert (m["match_id"], m["duration"], m["radiant_score"], m["dire_score"]) == (
        3241360537,
        1034,
        1,
        24,
    )
    out = dict(
        match_id=m["match_id"],
        seconds=m["duration"],
        radiant_kills=m["radiant_score"],
        dire_kills=m["dire_score"],
        radiant_team_id=m["radiant_team"]["team_id"],
        dire_team_id=m["dire_team"]["team_id"],
        radiant_win=m["radiant_win"],
    )
    for key in ("radiant_gold_adv", "radiant_xp_adv"):
        series = m[key]
        assert len(series) == 18
        out[key] = series
        out[key + "_positive_minutes"] = [i for i, v in enumerate(series) if v > 0]
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("library", type=Path)
    p.add_argument("match", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    cpdf = a.library / "papers/2026/cinder.pdf"
    rpdf = a.library / "industry/pdf/cod-ranked.pdf"
    digests = {x.name: hashlib.sha256(x.read_bytes()).hexdigest() for x in [cpdf, rpdf]}
    if digests != {
        "cinder.pdf": "c0752b1a675fc0ccb8148b31ee4ed5357cfaf0795e0207a4139cc81267e39761",
        "cod-ranked.pdf": "69aaeafb6a96992f7e799c8ba275b9a2bbdb2de97373ba7cdd33a983a266df29",
    }:
        raise ValueError("paper versions differ from the digitized source documents")
    out = {
        "8": cinder(cpdf),
        "66": ranked(rpdf),
        "179": match(a.match),
        "pdf_sha256": digests,
    }
    a.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")
