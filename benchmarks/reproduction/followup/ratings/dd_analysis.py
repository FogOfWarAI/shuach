"""Replay the three original DD-Elo figure drivers against verified public caches."""

import argparse
import contextlib
import functools
import hashlib
import inspect
import json
import os
import random
import runpy
import sys
from pathlib import Path

import numpy as np


def sha(path):
    with path.open("rb") as reader:
        return hashlib.file_digest(reader, "sha256").hexdigest()


def stats(values):
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return {
        "n": len(arr),
        "mean": float(arr.mean()) if arr.size else None,
        "median": float(np.median(arr)) if arr.size else None,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout", type=Path)
    p.add_argument("workdir", type=Path)
    p.add_argument("game_cache", type=Path)
    p.add_argument("player_cache", type=Path)
    p.add_argument(
        "--mate-cp",
        type=int,
        choices=(0, 3000),
        help="sensitivity analysis for nonnumeric #0 and #-0 centipawn entries",
    )
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    checkout = a.checkout.resolve()
    work = a.workdir.resolve()
    output = a.output.resolve()
    cache = work / "data/cache"
    cache.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for path, name, expected in [
        (
            a.game_cache,
            "game_data.csv",
            "c2c17d5a30b9bbb416a3e2ed7ba96deb9f91713716296724bc5ee19724c86416",
        ),
        (
            a.player_cache,
            "player_dict.pkl",
            "86a8523b2531c8a271dc8ec2e3011b216224cac5cdb094b5587373f34bee6dee",
        ),
    ]:
        source = path.resolve()
        target = cache / name
        if sha(source) != expected:
            raise ValueError("cache mismatch: " + name)
        if not target.exists():
            os.link(source, target)
        if not os.path.samefile(target, source) and sha(target) != expected:
            raise ValueError(target)
        hashes[name] = expected
    sys.path.insert(0, str(checkout))
    os.chdir(work)
    os.environ["MPLBACKEND"] = "Agg"
    import pandas as pd
    from matplotlib import pyplot as plt
    from matplotlib.axes import Axes

    replacements = {}
    if a.mate_cp is not None:
        original_read = pd.read_csv

        def read_with_mate_cp(path, *args, **kwargs):
            frame = original_read(path, *args, **kwargs)
            if "cp" in frame and not pd.api.types.is_numeric_dtype(frame.cp):
                mask = frame.cp.isin(["#0", "#-0"])
                if mask.any():
                    replacements[str(path)] = int(mask.sum())
                    frame["cp"] = pd.to_numeric(frame.cp.mask(mask, a.mate_cp), errors="raise")
            return frame

        pd.read_csv = read_with_mate_cp

    import src

    def compatible(fn):
        if "labels" in inspect.signature(fn).parameters:
            return fn

        @functools.wraps(fn)
        def boxplot(*args, **kwargs):
            if "labels" in kwargs:
                kwargs["tick_labels"] = kwargs.pop("labels")
            return fn(*args, **kwargs)

        return boxplot

    plt.boxplot = compatible(plt.boxplot)
    Axes.boxplot = compatible(Axes.boxplot)
    # These drivers call exactly the same deterministic transformation for each section.
    src.dd_elo = functools.lru_cache(maxsize=None)(src.dd_elo)
    report = {"cache_sha256": hashes, "sampling_seed": 20261206, "drivers": {}}
    for script, names in [
        ("AI_DA_IC", ("dist_area_pct", "dist_da", "dist_variant_ic")),
        ("LeadTime", ("dist_lead_time",)),
        ("StandardIC", ("dist_std_ic",)),
    ]:
        random.seed(20261206)
        sys.argv = [script, "--cache"]
        path = checkout / "src" / (script + ".py")
        log = work / (script + ".log")
        with log.open("w", encoding="utf8") as stream, contextlib.redirect_stdout(stream):
            state = runpy.run_path(str(path), run_name="__main__")
        lines = log.read_text(encoding="utf8").splitlines()
        failures = sum("Calling dd_elo failed" in x or "[CACHE MODE ERROR]" in x for x in lines)
        result = {
            "players": len(state["selected_players"]),
            "sha256": sha(path),
            "section_warnings": failures,
            "requested_players": state["NUM_RANDOM_PLAYERS"],
            "measures": {},
        }
        for name in names:
            val = state[name]
            result["measures"][name] = (
                {str(k): stats(v) for k, v in val.items()} if isinstance(val, dict) else stats(val)
            )
        report["drivers"][script] = result
        if a.mate_cp is not None:
            report["sensitivity"] = {
                "mate_cp": a.mate_cp,
                "sections": len(replacements),
                "ply_rows": sum(replacements.values()),
            }
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
        print(script, result, flush=True)
        del state
