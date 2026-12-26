# SPDX-License-Identifier: Apache-2.0
"""Geographically initialized spherical latency coordinates for candidate ranking."""

import numpy as np


class GeographicLatency:
    """Htrae adaptation consuming recorded median RTTs and supplied network IDs."""

    def __init__(self, coordinates, networks, *, ms_per_radian):
        geo = np.asarray(coordinates, dtype=float)
        if (
            geo.shape != (len(networks), 2)
            or not np.isfinite(geo).all()
            or np.any(np.abs(geo[:, 0]) > 90)
            or np.any(np.abs(geo[:, 1]) > 180)
            or not np.isfinite(ms_per_radian)
            or ms_per_radian <= 0
        ):
            raise ValueError("expected latitude/longitude degrees and a positive latency scale")
        lat, lon = np.radians(geo.T)
        self.initial = np.column_stack(
            (np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat))
        )
        self.positions = self.initial.copy()
        self.networks = tuple(networks)
        self.scale = ms_per_radian
        self.height = np.full(len(geo), 31.66)
        self.uncertainty = np.full(len(geo), 0.292)
        self.history = {}

    def _geometry(self, a, b):
        distance = np.arccos(np.clip(self.positions[a] @ self.positions[b], -1, 1)) * self.scale
        nearby = self.initial[a] @ self.initial[b] > np.cos(225 / 3958.8)
        shared = self.networks[a] is not None and self.networks[a] == self.networks[b]
        return distance, (0.8 if nearby and shared else 1.0)

    def predict(self, a, b):
        """Estimate RTT in milliseconds for two endpoint indices, using stored pair history
        when available. A self-pair has zero RTT."""
        if a == b:
            return 0.0
        pair = tuple(sorted((a, b)))
        if pair in self.history:
            return self.history[pair]
        distance, correction = self._geometry(a, b)
        return distance + correction * (self.height[a] + self.height[b])

    def observe(self, a, b, median_rtt):
        """Use one positive observed median RTT in milliseconds to update the two distinct
        endpoints' network coordinates and uncertainty."""
        if a == b or not np.isfinite(median_rtt) or median_rtt <= 0:
            raise ValueError("expected distinct endpoints and positive median RTT in milliseconds")
        distance, correction = self._geometry(a, b)
        predicted = distance + correction * (self.height[a] + self.height[b])
        error = median_rtt - predicted
        ids = [a, b]
        uncertainty = self.uncertainty[ids]
        trust = uncertainty / max(uncertainty.sum(), 1e-12)
        self.uncertainty[ids] = (1 - 0.25 * trust) * uncertainty + 0.25 * trust * abs(
            error
        ) / median_rtt
        self.history[tuple(sorted(ids))] = float(median_rtt)
        if error > 100 and (uncertainty < 0.292).all():
            return
        # Split each endpoint's residual between angular distance and access height.
        pos = self.positions[ids].copy()
        share = distance / max(predicted, 1e-12)
        step = 0.25 * trust * error
        self.height[ids] = np.maximum(0, self.height[ids] + (1 - share) * step / correction)
        for k, endpoint in enumerate(ids):
            tangent = (pos[k] @ pos[1 - k]) * pos[k] - pos[1 - k]
            norm = np.linalg.norm(tangent)
            if norm > 1e-12:
                angle = share * step[k] / self.scale
                self.positions[endpoint] = pos[k] * np.cos(angle) + tangent / norm * np.sin(angle)
