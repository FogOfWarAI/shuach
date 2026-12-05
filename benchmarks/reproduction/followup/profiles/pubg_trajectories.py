"""Reconstruct the solo behavioral trajectories by appearance for the original two populations."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from pubg_rank import SOLO, histories


@njit
def rank_errors(starts, places, features, selected):
    errors = np.zeros((selected.sum(), features.shape[1]))
    observed = np.flatnonzero(selected)
    out_ix = 0
    np.random.seed(414)
    for a, b in zip(starts[:-1], starts[1:]):
        shuf = np.random.permutation(b - a)
        if not selected[a:b].any():
            continue
        rank = np.empty(b - a)
        raw = places[a:b]
        for i in range(len(raw)):
            rank[i] = 1 + np.sum(raw < raw[i]) + 0.5 * (np.sum(raw == raw[i]) - 1)
        end = np.searchsorted(observed, b)
        team = observed[out_ix:end] - a
        for j in range(features.shape[1]):
            order = shuf[np.argsort(-features[a:b, j][shuf], kind="mergesort")]
            pr = np.empty(b - a)
            pr[order] = np.arange(1, b - a + 1)
            errors[out_ix:end, j] = np.abs(pr[team] - rank[team])
        out_ix = end
    return errors


def evaluate(cache):
    df = pd.read_parquet(cache / "cohort-1.parquet").sort_values(["game", "team", "player"])
    ids = df.player.to_numpy()
    raw = df[["kills", "damage", "dbno", "assists", "survival", "walking", "riding"]].to_numpy()
    x, _, n, wins = histories(ids, df.place.to_numpy(), df.field.to_numpy(), raw, 1)
    starts = np.r_[0, np.flatnonzero(np.diff(df.game)) + 1, len(df)]
    c = np.flatnonzero(n > 10)
    best = c[np.argsort(-(wins[c] / n[c]), kind="stable")]
    frequent = np.argsort(-n, kind="stable")
    frequent = frequent[n[frequent] > 100]
    previous = df.groupby("player", sort=False).cumcount().to_numpy()
    result = {}
    for key, cohort, cap in (("top_win_rate", best[:500], 10), ("frequent", frequent, 100)):
        selected = np.isin(ids, cohort) & (previous < cap)
        err = rank_errors(starts, df.place.to_numpy(), x, selected)
        indexes = previous[selected]
        curve = [err[indexes == i].mean(0).tolist() for i in range(cap)]
        small = np.isin(ids, cohort[:5]) & (previous < cap)
        frame = pd.DataFrame(x[small], columns=SOLO)
        # The ranking code negates rank percent; report the original feature orientation.
        frame["rank_percent"] *= -1
        result[key] = {
            "players": len(cohort),
            "scored_appearances": int(selected.sum()),
            "mean_absolute_full_lobby_rank_error_by_appearance": curve,
            "five_player_mean_pregame_features_by_appearance": frame.groupby(previous[small])
            .mean()
            .to_numpy()
            .tolist(),
        }
    return {
        "columns": SOLO,
        "cohorts": result,
        "scope": "Ranks are computed against every eligible opponent, then only the focal player's own error enters the appearance curve. The five-player feature curves are cohort means; ties in retrospective selection are broken by the archived player key.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.write_text(
        json.dumps(evaluate(a.cache), indent=2, allow_nan=False) + "\n",
        encoding="utf8",
        newline="\n",
    )
