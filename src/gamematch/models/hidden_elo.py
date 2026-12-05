# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 GameMatch contributors

"""Homomorphic score update from H-Elo algorithm 3, using OpenFHE CKKS-RNS."""

from math import isfinite


def encrypted_update(
    context, encrypted_player, encrypted_opponents, score_total, *, k=32.0, bootstrap=False
):
    """Compute updated ciphertexts without accessing the secret key.

    Each opponent ciphertext contains one opponent per packed player slot, under
    the same public key. The caller supplies the sum of public outcomes, either
    one common scalar or a CKKS packed plaintext. The polynomial's supported
    rating gap is [-2000, 2000]. Bootstrap requires the caller's bootstrap setup
    and evaluation keys. Range checks and rank proofs are handled externally.
    """
    if not isfinite(k) or k <= 0:
        raise ValueError("K must be positive and finite")
    if not encrypted_opponents:
        raise ValueError("at least one opponent required")
    expected_sum = None
    for opponent in encrypted_opponents:
        gap = context.EvalMult(context.EvalSub(opponent, encrypted_player), 1 / 400.0)
        expected = context.EvalChebyshevFunction(lambda x: 1 / (1 + 10**x), gap, -5.0, 5.0, 50)
        expected_sum = expected if expected_sum is None else context.EvalAdd(expected_sum, expected)
    residual = context.EvalAdd(context.EvalNegate(expected_sum), score_total)
    if bootstrap:
        residual = context.EvalBootstrap(residual)
    return context.EvalAdd(encrypted_player, context.EvalMult(residual, k))
