# SPDX-License-Identifier: Apache-2.0
"""Gaussian-logit data-uncertainty loss from Kim, Lee & Chung (2020)."""

import math
from operator import index

import torch
from torch import nn


class UncertainClassifier(nn.Module):
    """Return log marginal class probabilities from input-dependent mean and variance."""

    def __init__(self, inputs, hidden=256, classes=2):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU()
        )
        self.mean = nn.Linear(hidden, classes)
        self.log_scale = nn.Linear(hidden, classes)

    def forward(self, x, *, samples=32, noise=None):
        """Return log class probabilities averaged over sampled Gaussian logits. Optional
        noise has shape (samples, batch, classes)."""
        h = self.encoder(x)
        mu = self.mean(h)
        sigma = self.log_scale(h).clamp(-12.0, 8.0).exp()
        if noise is None:
            samples = index(samples)
            if samples < 1:
                raise ValueError("expected a positive number of Gaussian samples")
            noise = torch.randn((samples, *mu.shape), device=mu.device, dtype=mu.dtype)
        elif noise.ndim != 3 or noise.shape[1:] != mu.shape or not len(noise):
            raise ValueError("expected [sample, batch, class] Gaussian noise")
        logp = (mu[None, :, :] + sigma[None, :, :] * noise).log_softmax(-1)
        return torch.logsumexp(logp, dim=0) - math.log(len(noise))
