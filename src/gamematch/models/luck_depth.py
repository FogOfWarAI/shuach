# SPDX-License-Identifier: Apache-2.0
"""Bayesian luck and competition depth model for decisive duels (Jerdee & Newman)."""

import numpy as np
from scipy.special import expit


class LuckDepth:
    """Sample strengths, uniform luck alpha and half-Cauchy(4) depth beta by HMC.

    A win probability is alpha/2 + (1-alpha)*sigmoid(beta*(s1-s2)).
    Strengths have independent N(0,1/2) priors. fit() accepts winner-loser pairs.
    """

    def fit(self, contests, *, seed=0, warmup=300, draws=350, leapfrog=10):
        """Sample posterior player strengths, luck and depth from contest outcomes with the
        configured warmup and retained draws. Return self."""
        if any(not isinstance(n, int) or n < 1 for n in (warmup, draws, leapfrog)):
            raise ValueError("expected positive integer sampling budgets")
        index = {}
        winners, losers = [], []
        for winner, loser in contests:
            if winner == loser:
                raise ValueError("competitors must be distinct")
            winners.append(index.setdefault(winner, len(index)))
            losers.append(index.setdefault(loser, len(index)))
        if not winners:
            raise ValueError("expected at least one decisive contest")
        n = len(index)
        winners, losers = np.array(winners), np.array(losers)
        rng = np.random.default_rng(seed)

        def target(z):
            # Unconstrained coordinates for both hyperparameters, with Jacobians.
            s = z[:n]
            a = expit(z[n])
            if abs(z[-1]) > 20 or a == 1 or a == 0:
                return -np.inf, np.zeros_like(z)
            b = np.exp(z[-1])
            d = b * (s[winners] - s[losers])
            p = expit(d)
            mix = a / 2 + (1 - a) * p
            g = (1 - a) * p * (1 - p) / mix
            logp = np.log(mix).sum() - s @ s + np.log(a) + np.log1p(-a) + z[-1] - np.log(16 + b * b)
            grad = np.empty_like(z)
            grad[:n] = (
                b
                * (
                    np.bincount(winners, weights=g, minlength=n)
                    - np.bincount(losers, weights=g, minlength=n)
                )
                - 2 * s
            )
            grad[n] = np.sum((0.5 - p) / mix) * a * (1 - a) + 1 - 2 * a
            grad[-1] = g @ d + 1 - 2 * b * b / (16 + b * b)
            return logp, grad

        # Diagonal metric regularizes high-degree players' faster posterior dynamics.
        freq = np.bincount(np.concatenate((winners, losers)), minlength=n)
        scale = np.r_[1 / np.sqrt(2 + freq / 4), 0.35, 2 / np.sqrt(len(winners))]
        z = rng.normal(0.0, 0.1, size=n + 2)
        z[-2] = -2.0
        prob, grad = target(z)
        step, accepted, samples = 0.3, 0, []
        for i in range(warmup + draws):
            momentum = rng.normal(size=n + 2)
            old_kinetic = momentum @ momentum / 2
            q, h, direction = z.copy(), prob, grad.copy()
            momentum += step / 2 * scale * direction
            for j in range(rng.integers(leapfrog, 2 * leapfrog + 1)):
                q += step * scale * momentum
                h, direction = target(q)
                if not np.isfinite(h):
                    break
                momentum += step * scale * direction
            momentum -= step / 2 * scale * direction
            log_accept = h - prob + old_kinetic - momentum @ momentum / 2
            if np.log(rng.random()) < log_accept:
                z, prob, grad = q, h, direction
                accepted += int(i >= warmup)
            if i < warmup:
                step *= np.exp((min(1.0, np.exp(min(0.0, log_accept))) - 0.8) / np.sqrt(i + 1))
                step = np.clip(step, 0.01, 1.25)
            else:
                samples.append(z.copy())
        samples = np.array(samples)
        self.index = index
        self.strength = samples[:, :n]
        self.alpha = expit(samples[:, n])
        self.beta = np.exp(samples[:, n + 1])
        self.acceptance = accepted / draws
        return self

    def probabilities(self, pairs):
        """Posterior predictive win probability. Integrate unseen-player priors."""
        out = []
        nodes, weights = np.polynomial.hermite.hermgauss(16)
        cache = {}
        for a, b in pairs:
            if a == b:
                raise ValueError("expected distinct players")
            ia, ib = self.index.get(a), self.index.get(b)
            key = ia, ib
            if key not in cache:
                if ia is None and ib is None:
                    p = 0.5
                elif ia is None or ib is None:
                    known = self.strength[:, ib if ia is None else ia]
                    prob = (
                        expit(self.beta[:, None] * (known[:, None] - nodes))
                        @ weights
                        / np.sqrt(np.pi)
                    )
                    p = np.mean(self.alpha / 2 + (1 - self.alpha) * prob)
                    if ia is None:
                        p = 1 - p
                else:
                    d = self.strength[:, ia] - self.strength[:, ib]
                    p = np.mean(self.alpha / 2 + (1 - self.alpha) * expit(self.beta * d))
                cache[key] = p
            out.append(cache[key])
        return np.array(out)
