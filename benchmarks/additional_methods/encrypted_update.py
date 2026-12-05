# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 GameMatch contributors

"""Compare a single packed H-Elo update against the plaintext Elo score equation."""

import argparse
import json
from pathlib import Path

import numpy as np
import openfhe as fhe

from gamematch.models.hidden_elo import encrypted_update


def evaluate():
    params = fhe.CCParamsCKKSRNS()
    params.SetMultiplicativeDepth(10)
    params.SetScalingModSize(50)
    params.SetFirstModSize(60)
    params.SetBatchSize(16)
    params.SetSecurityLevel(fhe.SecurityLevel.HEStd_128_classic)
    context = fhe.GenCryptoContext(params)
    for feature in (
        fhe.PKESchemeFeature.PKE,
        fhe.PKESchemeFeature.KEYSWITCH,
        fhe.PKESchemeFeature.LEVELEDSHE,
        fhe.PKESchemeFeature.ADVANCEDSHE,
    ):
        context.Enable(feature)
    keys = context.KeyGen()
    context.EvalMultKeyGen(keys.secretKey)
    rng = np.random.default_rng(20261205)
    players = rng.uniform(500, 2500, 16)
    opponents = rng.uniform(500, 2500, (3, 16))
    scores = rng.choice([0.0, 0.5, 1.0], size=(3, 16)).sum(axis=0)

    def encrypt(ratings):
        return context.Encrypt(keys.publicKey, context.MakeCKKSPackedPlaintext(ratings.tolist()))

    cipher = encrypted_update(
        context,
        encrypt(players),
        [encrypt(row) for row in opponents],
        context.MakeCKKSPackedPlaintext(scores.tolist()),
    )
    result = context.Decrypt(keys.secretKey, cipher)
    result.SetLength(len(players))
    expected = players + 32 * (scores - (1 / (1 + 10 ** ((opponents - players) / 400))).sum(axis=0))
    error = abs(np.array(result.GetRealPackedValue()) - expected)
    if error.max() > 0.005:
        raise RuntimeError("encrypted update differs by more than 0.005 Elo points")
    return {
        "slots": 16,
        "opponents": 3,
        "polynomial_degree": 50,
        "bootstrap": False,
        "security_level": "HEStd_128_classic",
        "ring_dimension": context.GetRingDimension(),
        "max_abs_rating_error": float(error.max()),
        "mean_abs_rating_error": float(error.mean()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(evaluate(), indent=2) + "\n", encoding="utf-8", newline="\n")
