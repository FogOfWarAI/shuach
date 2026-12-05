"""Pre-match Elo, Glicko and TrueSkill on fixed-size teams in a ranked field."""

import math

import numpy as np
from numba import njit


@njit
def truncation(mean, variance, margin, draw):
    scale = math.sqrt(variance)
    t = mean / scale
    e = margin / scale
    if draw:
        a, b = e - abs(t), -e - abs(t)
        cdf_diff = (math.erfc(-a / math.sqrt(2)) - math.erfc(-b / math.sqrt(2))) / 2
        pa, pb = (
            math.exp(-a * a / 2) / math.sqrt(2 * math.pi),
            math.exp(-b * b / 2) / math.sqrt(2 * math.pi),
        )
        if cdf_diff <= 1e-100:
            return 0.0, max(margin * margin / 3, 1e-8)
        v = (pb - pa) / cdf_diff
        w = v * v + (a * pa - b * pb) / cdf_diff
        if t < 0:
            v = -v
    else:
        a = t - e
        if a < -12:
            inv = -1 / a
            v = -a + inv - 2 * inv**3 + 10 * inv**5 - 74 * inv**7
        else:
            v = math.exp(-a * a / 2) / math.sqrt(2 * math.pi) / (0.5 * math.erfc(-a / math.sqrt(2)))
        w = v * (v + a)
    return mean + scale * v, variance * max(1 - w, 1e-10)


@njit
def performance_posterior(mu, variance, places, margin):
    # The comparison graph is a chain in finish order. Each edge owns a
    # Gaussian message into each endpoint (precision and precision times mean).
    order = np.argsort(places, kind="mergesort")
    prec = 1.0 / variance[order]
    eta = mu[order] * prec
    n = len(order)
    msgs = np.zeros((n - 1, 2, 2))
    for iteration in range(10):
        largest = 0.0
        for step in range(2 * (n - 1)):
            forward = step < n - 1
            k = step if forward else 2 * n - 3 - step
            send = 1 if forward else 0
            lprec = prec[k] - msgs[k, 0, 0]
            rprec = prec[k + 1] - msgs[k, 1, 0]
            lv, rv = 1.0 / lprec, 1.0 / rprec
            lm = (eta[k] - msgs[k, 0, 1]) * lv
            rm = (eta[k + 1] - msgs[k, 1, 1]) * rv
            old = lv + rv
            post, pv = truncation(lm - rm, old, margin, places[order[k]] == places[order[k + 1]])
            cavity_mean, cavity_var = (rm, rv) if forward else (lm, lv)
            sign = -1 if forward else 1
            new_var = cavity_var + (cavity_var / old) ** 2 * (pv - old)
            new_mean = cavity_mean + sign * cavity_var / old * (post - (lm - rm))
            target = k + send
            new_pi = 1 / new_var
            new_tau = new_mean * new_pi
            dpi = new_pi - prec[target]
            dtau = new_tau - eta[target]
            largest = max(largest, abs(dtau), math.sqrt(abs(dpi)))
            prec[target] = new_pi
            eta[target] = new_tau
            msgs[k, send, 0] += dpi
            msgs[k, send, 1] += dtau
        if largest < 1e-5 and iteration > 0:
            break
    out_m, out_v = np.empty(n), np.empty(n)
    out_m[order] = eta / prec
    out_v[order] = 1 / prec
    return out_m, out_v


@njit
def replay(players, places, starts, mode, algorithm, size, tau, beta=4.16):
    n_players = players.max() + 1
    is_ts = algorithm == 2
    means = np.full(n_players, 25.0 if is_ts else 1500.0)
    deviations = np.full(n_players, 25 / 3 if is_ts else 350.0)
    predictions = np.empty(len(places))
    q = 0.0057565
    for ix in range(len(starts) - 1):
        start, stop = starts[ix], starts[ix + 1]
        ids = players[start * size : stop * size].reshape(-1, size)
        actual = places[start:stop]
        count = len(actual)
        old_m = means[ids.ravel()].reshape(-1, size)
        old_s = deviations[ids.ravel()].reshape(-1, size)
        prior_var = old_s**2 + (tau * tau if is_ts else 0.0)
        mu = np.empty(count)
        var = np.empty(count)
        used = np.ones((count, size))
        for t in range(count):
            if mode == 0:
                mu[t] = old_m[t].sum()
                var[t] = prior_var[t].sum()
            else:
                j = np.argmax(old_m[t]) if mode == 1 else np.argmin(old_m[t])
                mu[t] = old_m[t, j]
                var[t] = prior_var[t, j]
                used[t] = 0
                used[t, j] = 1
        predictions[start:stop] = mu
        if is_ts:
            effective_size = size if mode == 0 else 1
            pv = var + effective_size * beta**2
            # Draw probability 0.1 gives normal quantile Phi^-1(0.55).
            out_m, out_v = performance_posterior(
                mu, pv, actual, 0.12566134685507416 * math.sqrt(2 * effective_size) * beta
            )
            for i in range(count):
                for j in range(size):
                    p = ids[i, j]
                    if used[i, j]:
                        weight = prior_var[i, j] / pv[i]
                        means[p] += weight * (out_m[i] - mu[i])
                        deviations[p] = math.sqrt(
                            max(1e-10, prior_var[i, j] + weight**2 * (out_v[i] - pv[i]))
                        )
            continue
        pairs = count * (count - 1) / 2
        for i in range(count):
            expected, observed, g_sum, g2_sum = 0.0, 0.0, 0.0, 0.0
            for j in range(count):
                if i == j:
                    continue
                diff = (mu[i] - mu[j]) / 400
                if algorithm == 1:
                    diff *= math.log(10) / math.sqrt(1 + 3 * q * q * (var[i] + var[j]) / math.pi**2)
                    g = 1 / math.sqrt(1 + 3 * q * q * var[j] / math.pi**2)
                    g_sum += g
                    g2_sum += g * g
                expected += 1 / (1 + math.exp(-max(-600.0, min(600.0, diff))))
                observed += (actual[i] < actual[j]) + 0.5 * (actual[i] == actual[j])
            prob = expected / pairs
            difference = observed / pairs - prob
            new_var = var[i]
            if algorithm == 0:
                delta = 10 * difference
            else:
                new_var = 1 / (1 / var[i] + q * q * g2_sum * prob * (1 - prob))
                delta = q * new_var * g_sum * difference
            for j in range(size):
                p = ids[i, j]
                total = old_m[i].sum()
                means[p] += delta * (old_m[i, j] / total if abs(total) > 1e-12 else 1 / size)
                if algorithm == 1:
                    deviations[p] += (
                        (math.sqrt(new_var) - math.sqrt(var[i])) * old_s[i, j] / old_s[i].sum()
                    )
    return predictions, means
