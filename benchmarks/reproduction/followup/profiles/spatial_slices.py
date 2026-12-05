"""Transfer minimap, time-slice and action-value measurements to LoL match timelines."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "predictions"))
from ranked_timelines import SOURCE, read


def snapshot(g, t):
    a = g["data"][t - 1]
    xy = g["pos"][t - 1].astype(float)
    if not np.isfinite(xy).all():
        return None
    resources = a[:5, :3].sum(0) - a[5:, :3].sum(0)
    cross = np.linalg.norm(xy[:5, None] - xy[None, 5:], axis=2)
    cent = [side.mean(0) for side in (xy[:5], xy[5:])]
    spread = [np.linalg.norm(side - c, axis=1).mean() for side, c in zip((xy[:5], xy[5:]), cent)]
    advance = [(xy[:5].sum(1) / 30000).mean(), (1 - xy[5:].sum(1) / 30000).mean()]
    near_a = (cross.min(1) < 1500).sum()
    near_b = (cross.min(0) < 1500).sum()
    return np.r_[
        resources,
        advance[0] - advance[1],
        spread[0] - spread[1],
        near_a - near_b,
        (cross < 1500).sum(),
    ]


def evaluate(path):
    games, hashes = read(path)
    output = []
    for t in (5, 10, 15, 20):
        x, y, split, old = [], [], [], []
        for g in games:
            if len(g["data"]) < t:
                continue
            now, prev = snapshot(g, t), snapshot(g, t - 2)
            if now is None or prev is None:
                continue
            x.append(np.r_[now, now - prev])
            old.append(prev)
            y.append(g["y"])
            split.append(g["fold"])
        x, y, split, old = map(np.asarray, (x, y, split, old))
        tr, va, te = split == 0, split == 1, split == 2
        metrics = {}
        for name, cols in (
            ("resources", list(range(3))),
            ("positions", list(range(3, 7))),
            ("resources_and_positions", list(range(7))),
            ("two_minute_dynamics", list(range(14))),
        ):
            best = None
            for c in (0.01, 0.1, 1.0):
                fit = make_pipeline(StandardScaler(), LogisticRegression(C=c)).fit(
                    x[tr][:, cols], y[tr]
                )
                val = log_loss(y[va], fit.predict_proba(x[va][:, cols])[:, 1])
                if best is None or val < best[0]:
                    best = (val, c, fit)
            _, c, fit = best
            p = fit.predict_proba(x[te][:, cols])[:, 1]
            metrics[name] = {
                "C": c,
                "log_loss": log_loss(y[te], p),
                "auc": roc_auc_score(y[te], p),
                "standardized_logit_coefficients": fit[-1].coef_[0].tolist(),
            }
            if name == "resources_and_positions":
                # Evaluate both endpoints using the same frozen scoring rule.
                change = p - fit.predict_proba(old[te])[:, 1]
                kills = x[te, 9]
                metrics[name]["two_minute_value_change_by_net_eliminations"] = {
                    group: {
                        "n": int(mask.sum()),
                        "mean_win_probability_change": float(change[mask].mean()),
                    }
                    for group, mask in (
                        ("negative", kills < 0),
                        ("zero", kills == 0),
                        ("positive", kills > 0),
                    )
                    if mask.any()
                }
        output.append(
            {"minute": t, "games_by_fold": [int(z.sum()) for z in (tr, va, te)], "models": metrics}
        )
    return {
        "source": SOURCE,
        "input_sha256": hashes,
        "train_regions": ["BR1", "EUN1", "EUW1", "KR"],
        "validation": ["LA1"],
        "test": ["NA1", "OC1"],
        "results": output,
        "features": [
            "gold gap",
            "experience gap",
            "eliminations gap",
            "advance toward opposing base gap",
            "within-team spread gap",
            "nearby-opponent player count gap",
            "cross-team near pairs",
        ],
        "scope": "Minute-resolution omniscient replay coordinates stand in for minimap video. Visible area and action identities are unavailable. Value changes are associated with observed joint state changes over two minutes; attribution to a specific player is unidentified.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("timelines", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.write_text(
        json.dumps(evaluate(a.timelines), indent=2, allow_nan=False) + "\n",
        encoding="utf8",
        newline="\n",
    )
