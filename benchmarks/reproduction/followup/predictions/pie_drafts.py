"""Compare the paper PIE team encoder with the Shuach adaptation on identical held-out drafts."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from team_effects import draft_days, metrics
from torch.nn import functional as F

from gamematch.models.pie import PIERating
from gamematch.models.survey_team_effects import MonotoneTeamRating


def evaluate(path):
    torch.set_num_threads(1)
    players, days, labels, control = {}, [], [], []
    adapted = MonotoneTeamRating()
    for date, fixtures in draft_days(path):
        batch, winners, changes = [], [], Counter()
        for teams, _, blue_won in fixtures:
            batch.append([[players.setdefault(p, len(players)) for p in team] for team in teams])
            winners.append(1 - blue_won)
            if date >= "2020-07-01":
                labels.append(blue_won)
                control.append(adapted.probabilities(teams)[0])
            changes.update(adapted.gradients(teams, 1 - blue_won))
        adapted.skill.update(changes)
        days.append((date, torch.tensor(batch), torch.tensor(winners)))

    def replay(seed, rate, validation):
        torch.manual_seed(seed)
        model = PIERating(len(players), dimension=8)
        optimizer = torch.optim.SGD(model.parameters(), lr=rate)
        observed, predicted = [], []
        for date, teams, winner in days:
            if validation and date >= "2020-07-01":
                break
            logits = model.team_logits(teams)
            if date >= ("2020-06-01" if validation else "2020-07-01"):
                predicted.extend(logits.detach().softmax(-1)[:, 0].tolist())
                observed.extend((1 - winner).tolist())
            # All games on the date are scored before its first gradient step.
            optimizer.zero_grad()
            F.cross_entropy(logits, winner).backward()
            optimizer.step()
        return metrics(observed, predicted)

    runs = []
    for seed in range(5):
        grid = {lr: replay(seed, lr, True)["log_loss"] for lr in (0.01, 0.05)}
        rate = min(grid, key=grid.get)
        runs.append(
            {
                "seed": seed,
                "june_validation_nll": grid,
                "selected_lr": rate,
                "holdout": replay(seed, rate, False),
            }
        )
    return {
        "record": 40,
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "cutoff": "2020-07-01",
        "test": len(labels),
        "train": sum(len(w) for day, _, w in days if day < "2020-07-01"),
        "protocol": "Shuach chronological transfer. Same fixture reader, dates and player IDs "
        "for both models. Preallocate random embeddings by ID only. Fit one mean "
        "cross-entropy gradient per date, with seed-specific LR selected on June.",
        "shuach_log_mean_exp": metrics(labels, control),
        "paper_pie": runs,
        "paper_pie_mean": {
            k: float(np.mean([r["holdout"][k] for r in runs])) for k in runs[0]["holdout"]
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("drafts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(evaluate(args.drafts), indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
