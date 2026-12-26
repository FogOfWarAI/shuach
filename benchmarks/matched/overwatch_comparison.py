# SPDX-License-Identifier: Apache-2.0
"""Matched Overwatch prequential evaluation, including the team PIE draw adaptation."""

import argparse
import hashlib
import json
from functools import partial
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from gamematch.data.events import load_overwatch, temporal_boundaries
from gamematch.models.pie import PIERating
from gamematch.rating_runner import (
    calibration_features,
    evaluate_probabilities,
    fit_calibration,
    replay,
)


class OnlineTeamPIE:
    """One plain SGD step per delivered result, touching the 12 participating rows.

    SGD has no momentum or weight decay: inactive embeddings have exactly zero
    update. The encoders carry over between matches. A new player starts with
    the same zero vector as every other newcomer.
    """

    def __init__(self, seed):
        torch.manual_seed(seed)
        self.model = PIERating(12, dimension=8, layers=1)
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.01)
        self.slots = torch.arange(12).reshape(1, 2, 6)
        self.ids = {}
        self.skills = np.zeros((4096, 8), dtype=np.float32)

    def load_rosters(self, teams):
        ids = [self.ids.setdefault(p, len(self.ids)) for team in teams for p in team]
        if len(self.ids) > len(self.skills):
            self.skills = np.concatenate([self.skills, np.zeros_like(self.skills)])
        with torch.no_grad():
            self.model.skills.weight[1:].copy_(torch.from_numpy(self.skills[ids]))
        return ids

    @torch.no_grad()
    def features(self, teams):
        self.load_rosters(teams)
        left, right = self.model.team_logits(self.slots)[0]
        return (left - right).item()

    def update(self, teams, outcome):
        ids = self.load_rosters(teams)
        logits = self.model.team_logits(self.slots)[0]
        self.optimizer.zero_grad(set_to_none=True)
        target = logits.new_tensor(outcome / 2)
        F.binary_cross_entropy_with_logits(logits[0] - logits[1], target).backward()
        self.optimizer.step()
        self.skills[ids] = self.model.skills.weight[1:].detach().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=("prior", "elo", "openskill", "trueskill", "pie"),
        default=["prior", "elo", "openskill", "trueskill", "pie"],
    )
    parser.add_argument("--pie-seeds", nargs="+", type=int, default=list(range(5)))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    events, source = load_overwatch(args.data, feedback_delay=0)
    if source["sha256"] != "ffefc2e77e5769e79f25951af70c04bdda56fa2c7934067a823a76a1400b5d1a":
        raise ValueError("Expected the archived primary Overwatch export")
    bounds = temporal_boundaries(events, 0.7, 0.15)
    time = np.array([e.time for e in events])
    available = np.array([e.available_at for e in events])
    domain = np.array([e.domain for e in events])
    y = np.array([e.outcome for e in events])
    row = np.array([e.row_id for e in events])
    valid = (time >= bounds[0]) & (time < bounds[1]) & (available < bounds[1])
    test = time >= bounds[1]
    train = (time < bounds[0]) & (available < bounds[0])
    counts = list(map(int, (train.sum(), valid.sum(), test.sum())))
    if list(bounds) != [1587333162.0, 1589008940.0] or counts != [40738, 8730, 8732]:
        raise ValueError("Primary cohort or availability boundaries changed")
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = dict(
        source_sha256=source["sha256"],
        retained=len(events),
        boundaries=bounds,
        split_counts=counts,
        outcome_order=["blue_loss", "draw", "blue_win"],
        test_outcome_counts=np.bincount(y[test], minlength=3).tolist(),
        test_row_sha256=hashlib.sha256("\n".join(row[test]).encode()).hexdigest(),
        dependencies={
            k: version(k) for k in ("torch", "scikit-learn", "numpy", "trueskill", "openskill")
        },
    )
    for name in args.models:
        for seed in args.pie_seeds if name == "pie" else [0]:
            for separate in [False] if name == "prior" else [False, True]:
                tag = f"{name}-{'separate' if separate else 'pooled'}-{seed}"
                destination = args.output / tag
                destination.mkdir(exist_ok=True)
                result_path = destination / "result.json"
                if result_path.exists():
                    continue
                if name == "prior":
                    score = np.zeros(len(events))
                else:
                    factory = partial(OnlineTeamPIE, seed) if name == "pie" else None
                    score, _, _ = replay(events, name, separate, model_factory=factory)
                calibrator = fit_calibration(score, domain, y, valid)
                p = calibrator.predict_proba(calibration_features(score, domain))
                metrics = evaluate_probabilities(y, p, test)
                np.savez_compressed(
                    destination / "predictions.npz",
                    row_id=row[test],
                    y=y[test],
                    p=p[test],
                    score=score[test],
                    domain=domain[test],
                )
                result = dict(
                    model=name, separate=separate, seed=seed, protocol=protocol, metrics=metrics
                )
                tmp = result_path.with_suffix(".tmp")
                tmp.write_text(
                    json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8"
                )
                tmp.replace(result_path)
                print(tag, metrics["log_loss"], flush=True)


if __name__ == "__main__":
    main()
