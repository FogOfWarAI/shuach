"""Replay the three published SelfAid workload shapes in an offline service-ring model."""

import argparse
import json
from pathlib import Path

import numpy as np


def trial(rates, seed, crashes):
    seconds = len(rates)
    rng = np.random.default_rng(seed)
    # Pre-draw workload, request routing and failure schedule. The no-failure
    # control sees exactly the same demand and routing variates.
    demand = rng.poisson(rates)
    routing = rng.random((seconds, int(demand.max()) + 1))
    failed_ids = rng.permutation(100)[:40]
    failure_ticks = dict(zip(np.linspace(seconds // 2, seconds - 1, 40, dtype=int), failed_ids))
    alive = np.ones(100, dtype=bool)
    ring = [0]
    overload = np.zeros(100)
    ignored = np.zeros(100)
    stale_routes = 0
    response = 0.0
    delivered = 0
    average = 0.0
    for t, n in enumerate(demand):
        if crashes and t in failure_ticks:
            alive[failure_ticks[t]] = False
        # The last announcement persists until the next maintenance tick.
        dest = np.array(ring)[np.floor(routing[t, :n] * len(ring)).astype(int)]
        arrivals = np.bincount(dest, minlength=100)
        overload += (arrivals > 2) & alive
        answered = np.minimum(arrivals, 4) * alive
        ignored += arrivals * alive - answered
        stale_routes += int(arrivals[~alive].sum())
        delivered += answered.sum()
        response += answered.sum() * 0.08 + (n - answered.sum()) * 4.95
        average = 0.9 * average + 0.1 * n
        if (t + 1) % 10 == 0:
            ring = [p for p in ring if alive[p]]
            target = max(1, int(np.ceil(average / 2)))
            if len(ring) < target:
                ring.append(next(p for p in range(100) if alive[p] and p not in ring))
            elif len(ring) > target:
                ring.pop()
    if delivered + ignored.sum() + stale_routes != demand.sum():
        raise RuntimeError("inconsistent request accounting")
    return {
        "overload_ratio_mean": float((overload / seconds).mean()),
        "sr_seconds": float(response / demand.sum()),
        "unanswered": int(ignored.sum()) + stale_routes,
        "snrf_received_minus_responses": int(ignored.sum()),
        "stale_routes": stale_routes,
        "requests": int(demand.sum()),
        "remaining_hosts": int(alive.sum()),
    }


def evaluate():
    seconds = 1000
    t = np.arange(seconds) / seconds
    rates = {}
    for name, rate in (("low", 1), ("medium", 5), ("high", 15)):
        rates["uniform_" + name] = np.full(seconds, rate)
        rates["peak_" + name] = np.where(t < 0.6, t / 0.6, (1 - t) / 0.4) * rate
    rates["step_low_medium"] = np.where(t < 0.6, 1, 5)
    rates["step_medium_high"] = np.where(t < 0.6, 5, 15)
    result = {}
    for name, r in rates.items():
        pairs = [(trial(r, seed, False), trial(r, seed, True)) for seed in range(16)]
        result[name] = {}
        for idx, label in enumerate(("healthy", "crash_stop")):
            result[name][label] = {
                k: float(np.mean([p[idx][k] for p in pairs])) for k in pairs[0][idx]
            }
        result[name]["paired_mean_change"] = {
            k: float(np.mean([b[k] - a[k] for a, b in pairs]))
            for k in (
                "overload_ratio_mean",
                "sr_seconds",
                "unanswered",
                "snrf_received_minus_responses",
                "stale_routes",
            )
        }
    return {
        "record": 170,
        "source": "https://www.researchgate.net/publication/327297039",
        "protocol": "100 hosts, 40 crash-stops uniformly spaced over final half. Uniform 1/5/15 requests per second, triangular peaks at 60%, steps 1→5 and 5→15 at 60%. Sixteen paired seeds.",
        "local_choices": "1000 one-second ticks, Poisson request counts, uniform assignment to advertised ring, EWMA target one instance per 2 req/s, preferred/max node capacities 2/4 per second, maintenance every 10 s with at most one admission/removal, zero processing time, healthy excess lookup latency 80 ms and 5 s timeout minus 50 ms ELSN. OTR averaged over all original 100 peers.",
        "results": result,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(evaluate(), indent=2) + "\n", encoding="utf8")
