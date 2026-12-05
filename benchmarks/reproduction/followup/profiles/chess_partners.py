"""Evaluate skill-compatible piece choices in Hand and Brain chess with exact KRvK tables."""

import argparse
import hashlib
import json
import random
from collections import Counter
from functools import lru_cache
from pathlib import Path

import chess
import chess.syzygy

HASHES = {
    "KRvK.rtbw": "386fbde73308e49a4207836922c68b30b664e83c5a37f7fa37305a15cd16f2f1",
    "KRvK.rtbz": "cab59f42e75c2a25da3939231850a79fa838593fff5c28d7772da92062ed965a",
}


def starting_positions(tb, n):
    rng = random.Random(1658)
    positions = set()
    while len(positions) < n:
        board = chess.Board(None)
        squares = rng.sample(range(64), 3)
        for s, p in zip(squares, ["K", "R", "k"]):
            board.set_piece_at(s, chess.Piece.from_symbol(p))
        if board.is_valid() and tb.probe_wdl(board) == 2:
            positions.add(board.board_fen())
    return sorted(positions)


def evaluate(directory, n):
    for name, digest in HASHES.items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Unexpected Syzygy table")
    with chess.syzygy.open_tablebase(str(directory)) as tb:

        @lru_cache(maxsize=24000)
        def options(placement, turn):
            board = chess.Board(placement + " " + ("w" if turn else "b") + " - - 0 1")
            moves = []
            for move in sorted(board.legal_moves, key=lambda m: m.uci()):
                piece = board.piece_type_at(move.from_square)
                board.push(move)
                # Utility in the mover's perspective. Preserve the result first,
                # then approach mate in winning lines or postpone it in losing lines.
                wdl = -tb.probe_wdl(board)
                distance = abs(tb.probe_dtz(board))
                value = (1 if wdl > 0 else -1 if wdl < 0 else 0) * (1 - distance / 256)
                board.pop()
                moves.append((move, piece, value))
            return moves

        starts = starting_positions(tb, n)
        scores = {}
        for skill in [0.35, 0.8]:
            arms = {}
            for policy in ["best_single_move", "partner_expected_value"]:
                outcomes = Counter()
                lengths = []
                for i, fen in enumerate(starts):
                    rng = random.Random(20261206 + i)
                    board = chess.Board(fen + " w - - 0 1")
                    for ply in range(80):
                        if board.is_game_over() or board.can_claim_threefold_repetition():
                            break
                        moves = options(board.board_fen(), board.turn)
                        if board.turn:
                            by_piece = {
                                p: [m for m in moves if m[1] == p]
                                for p in sorted({m[1] for m in moves})
                            }

                            def group_score(group):
                                best = max(x[2] for x in group)
                                if policy == "best_single_move":
                                    return best
                                return skill * best + (1 - skill) * sum(x[2] for x in group) / len(
                                    group
                                )

                            group = max(by_piece.values(), key=group_score)
                            chosen = (
                                max(group, key=lambda x: x[2])
                                if rng.random() < skill
                                else rng.choice(group)
                            )
                        else:
                            chosen = max(moves, key=lambda x: x[2])
                        board.push(chosen[0])
                    outcome = board.outcome(claim_draw=True)
                    result = (
                        "white_mate"
                        if outcome and outcome.winner == chess.WHITE
                        else "draw"
                        if outcome
                        else "unfinished_at_80"
                    )
                    outcomes[result] += 1
                    lengths.append(len(board.move_stack))
                arms[policy] = {
                    "outcomes": dict(outcomes),
                    "mate_fraction": outcomes["white_mate"] / n,
                    "mean_plies": sum(lengths) / n,
                }
            scores[str(skill)] = arms
    return {
        "source": "https://arxiv.org/abs/2405.05066",
        "author_code": "https://github.com/CSSLab/senior-partner-chess",
        "syzygy": "https://tablebase.lichess.ovh/tables/standard/",
        "sha256": HASHES,
        "paired_initial_positions": n,
        "results": scores,
        "scope": "Synthetic Hand and Brain endgames on distinct, legal, tablebase-winning KRvK positions. The senior names a piece. A controlled junior plays a tablebase-best move for that piece with the stated probability or samples uniformly. Black optimizes the same outcome/distance order. The same starts and RNG seeds are paired. This is not the paper's full-board trained Leela/Maia evaluation or a human trial.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tables", type=Path)
    p.add_argument("--positions", type=int, default=180)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    a.output.write_text(
        json.dumps(evaluate(a.tables, a.positions), indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )
