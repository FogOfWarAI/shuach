"""Chronological cross-validation of PUBG hybrids from behavioural ratings, tables I and II."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def ordinal(x, y):
    levels, labels = np.unique(y, return_inverse=True)
    cuts = len(levels) - 1
    freq = np.cumsum(np.bincount(labels))[:-1] / len(labels)
    intercept = np.log(freq / (1 - freq))
    initial = np.r_[np.zeros(x.shape[1]), intercept[0], np.log(np.diff(intercept))]

    def unpack(params):
        raw = params[x.shape[1] :]
        return raw[0] + np.r_[0.0, np.cumsum(np.exp(raw[1:]))]

    def objective(params):
        thresholds = unpack(params)
        eta = x @ params[: x.shape[1]]
        extended = np.r_[-np.inf, thresholds, np.inf]
        lo = expit(extended[labels] - eta)
        hi = expit(extended[labels + 1] - eta)
        prob = np.maximum(hi - lo, 1e-15)
        low_gradient = lo * (1 - lo) / prob
        high_gradient = hi * (1 - hi) / prob
        gradient = (x.T @ (high_gradient - low_gradient)) / len(y)
        cut_grad = (
            np.bincount(labels, low_gradient, minlength=cuts + 1)[1:]
            - np.bincount(labels, high_gradient, minlength=cuts + 1)[:-1]
        ) / len(y)
        rev = np.cumsum(cut_grad[::-1])[::-1]
        rev[1:] *= np.exp(params[x.shape[1] + 1 :])
        return -np.log(prob).mean(), np.r_[gradient, rev]

    fit = minimize(
        objective,
        initial,
        jac=True,
        method="L-BFGS-B",
        bounds=[(None, None)] * (x.shape[1] + 1) + [(-10.0, 4.0)] * (cuts - 1),
        options={"maxiter": 200, "ftol": 1e-8},
    )
    # Larger skill predicts a smaller placement.
    coef = -fit.x[: x.shape[1]]
    return coef / max(abs(coef).sum(), 1e-12), {
        "converged": bool(fit.success),
        "iterations": fit.nit,
        "loss": float(fit.fun),
        "levels": len(levels),
        "termination": str(fit.message),
    }


def loadings(train):
    # Two components, varimax followed by an oblique promax (power 4) rotation.
    w, v = np.linalg.eigh(np.cov(train, rowvar=False))
    raw = v[:, -2:] * np.sqrt(np.maximum(w[-2:], 0.0))
    u = np.eye(2)
    for _ in range(25):
        rotated = raw @ u
        left, _, right = np.linalg.svd(
            raw.T @ (rotated**3 - rotated @ (np.diag((rotated**2).mean(0))))
        )
        u_new = left @ right
        if np.allclose(u, u_new, atol=1e-7):
            break
        u = u_new
    rot = raw @ u
    transform = np.linalg.lstsq(rot, np.sign(rot) * abs(rot) ** 4, rcond=None)[0]
    factors = rot @ transform
    factors *= np.sign(factors[np.argmax(abs(factors), axis=0), np.arange(2)])
    return factors / np.maximum(abs(factors).sum(0), 1e-12)


def hybrids(x, df_place, starts):
    predictors = {
        name: np.zeros(len(df_place)) for name in ("equal_z", "printed_weights", "promax_ordinal")
    }
    bounds = np.linspace(0, len(starts) - 1, 7, dtype=int)
    reports = []
    for a, b in zip(bounds[1:-1], bounds[2:]):
        start, end = 2 * starts[a], 2 * starts[b]
        scale = StandardScaler().fit(x[:start])
        train = scale.transform(x[:start]).astype(float)
        test = scale.transform(x[start:end])
        # Score both teammates separately before MAX aggregation.
        skill = [2, 1, 3]
        strategy = [5, 6, 7]
        ids = skill + strategy
        with threadpool_limits(1):
            rotation = loadings(train[:, ids])
            factors = np.c_[train[:, ids] @ rotation, train[:, [0, 8]]]
            weights, fit = ordinal(factors, np.repeat(df_place[: start // 2], 2))
            test_factors = np.c_[test[:, ids] @ rotation, test[:, [0, 8]]]
            predicted = test_factors @ weights
        # Published PUBG coefficients; rank feature is oriented towards better finishes.
        printed = (
            test[:, skill] @ np.array([0.344754, 0.331903, 0.323343]) * 0.257153
            + test[:, strategy] @ np.array([0.396166, 0.337053, 0.266781]) * 0.351819
            + test[:, 0] * 0.283292
            + test[:, 8] * 0.107736
        )
        for name, pred in (
            ("equal_z", test.sum(1)),
            ("printed_weights", printed),
            ("promax_ordinal", predicted),
        ):
            predictors[name][start // 2 : end // 2] = pred.reshape(-1, 2).max(1)
        reports.append(
            {
                "train_matches": int(a),
                "test_matches": int(b - a),
                "fit": fit,
                "rotation": rotation.tolist(),
                "weights": weights.tolist(),
            }
        )
        print("ordinal fold", a, b, fit, flush=True)
    return predictors, reports
