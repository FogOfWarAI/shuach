# SPDX-License-Identifier: Apache-2.0
"""Signal-matched Gaussian rating control (Nozawa, Theorem 3.3)."""

from math import isfinite, sqrt


def optimal_filter(correlation, persistence, noise_sd):
    """Return (gain, rating SD, next population skill-rating correlation).

    The current latent skill has unit variance, Gaussian drift has persistence
    lambda, and game residual noise has standard deviation beta. This describes
    one population transition in the paper's controlled mean-field model.
    """
    if (not 0 < correlation < 1 or not 0 < persistence < 1 or not isfinite(noise_sd)
            or noise_sd <= 0):
        raise ValueError("expected r and lambda in (0,1) and a positive noise scale")
    uncertainty = 1 - correlation**2
    gain = uncertainty/(2*uncertainty + noise_sd**2)
    return gain, correlation, persistence*sqrt(correlation**2 + gain*uncertainty)
