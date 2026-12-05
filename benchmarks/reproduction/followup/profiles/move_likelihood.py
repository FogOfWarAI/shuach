"""Compare Maia-2 move forecasts with a SHUACH likelihood-based chess skill measurement."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import chess
import chess.pgn
import numpy as np
import pandas as pd
import torch
import zstandard
from maia2 import inference, model
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

SOURCE_SHA = "aa40b3671fa3cf1072eb182892cd90b0e1e003a4a5943492f64b77e7f3fd1635"


def examples(path):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SOURCE_SHA:
            raise ValueError("unexpected Lichess 2013-01 archive")
    candidates = {0: [], 1: []}
    headers = {}
    with (
        path.open("rb") as f,
        io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(f), encoding="utf8") as lines,
    ):
        for line in lines:
            if line.startswith("["):
                k, v = line.rstrip()[1:-1].split(" ", 1)
                headers[k] = v[1:-1]
            elif line.startswith("1."):
                if headers["TimeControl"] == "180+0" and headers["UTCDate"] >= "2013.01.22":
                    white = int(headers["WhiteElo"])
                    black = int(headers["BlackElo"])
                    if white <= 1400 or white >= 1800:
                        key = hashlib.sha256(headers["Site"].encode()).digest()
                        candidates[int(white >= 1800)].append((key, white, black, line))
                headers = {}
    rows = []
    selected = []
    for label, games in candidates.items():
        seen = 0
        for _, white, black, moves in sorted(games):
            game = chess.pgn.read_game(io.StringIO(moves))
            played = list(game.mainline_moves())
            if len(played) < 29 or game.errors:
                continue
            board = game.board()
            for i, m in enumerate(played[:29]):
                if i in (10, 16, 22, 28):
                    rows.append(
                        {
                            "game": len(selected),
                            "move": m.uci(),
                            "board": board.fen(),
                            "active_elo": white,
                            "opponent_elo": black,
                            "legal": board.legal_moves.count(),
                        }
                    )
                board.push(m)
            selected.append(label)
            seen += 1
            if seen == 300:
                break
    return pd.DataFrame(rows), np.array(selected)


def evaluate(archive, weights):
    x, y = examples(archive)
    net = model.from_pretrained("blitz", device="cpu", save_root=str(weights))
    designs = {
        "published_conditioning": (x.active_elo, x.opponent_elo),
        "ratings_masked": (1600, 1600),
        "low_skill_hypothesis": (1200, 1600),
        "high_skill_hypothesis": (2000, 1600),
    }
    score = {}
    logp = {}
    for name, (self_elo, opponent) in designs.items():
        data = x.assign(active_elo=self_elo, opponent_elo=opponent).copy()
        result, accuracy = inference.inference_batch(
            data, net, verbose=False, batch_size=64, num_workers=0
        )
        prob = [p[m] for p, m in zip(result.move_probs, x.move)]
        # Author API rounds probabilities to 4 digits. Half-unit floor for zeros.
        logp[name] = np.log(np.maximum(0.00005, prob))
        score[name] = {
            "top_one_accuracy": accuracy,
            "mean_played_move_nll": float(-logp[name].mean()),
            "rounded_zero_count": int(np.sum(np.array(prob) == 0)),
        }
    odds = (logp["high_skill_hypothesis"] - logp["low_skill_hypothesis"]).reshape(-1, 4).sum(1)
    return {
        "source": "https://github.com/CSSLab/maia2/tree/f2a55e6d616907c092aad73cde7db9fbcb863515",
        "blitz_checkpoint_sha256": "5090d5d0d49dc29787c08d13febbed5b2da81a18c2ddcd8a90070cd3b43c44b2",
        "archive_sha256": SOURCE_SHA,
        "games_by_tier": np.bincount(y).tolist(),
        "positions": len(x),
        "move_prediction": {
            "uniform_legal": {
                "top_one_accuracy_in_expectation": float((1 / x.legal).mean()),
                "mean_played_move_nll": float(np.log(x.legal).mean()),
            },
            **score,
        },
        "shuach_rating_measurement": {
            "balanced_accuracy": balanced_accuracy_score(y, odds > 0),
            "auc": roc_auc_score(y, odds),
            "masked_equal_prior_balanced_accuracy": 0.5,
            "masked_equal_prior_auc": 0.5,
        },
        "protocol": "Same four observed white plies (11, 17, 23, 29) from 3+0 games; low <=1400, high >=1800, max 300 games per stratum selected by site hash. For inverse inference neither actual Elo enters the model. This is a measurement after four moves, not a pre-match prediction.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    torch.set_num_threads(4)
    a.output.write_text(
        json.dumps(evaluate(a.archive, a.weights), indent=2, allow_nan=False) + "\n",
        encoding="utf8",
        newline="\n",
    )
