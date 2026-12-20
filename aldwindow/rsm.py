"""Chapter 2b: response-surface optimisation around the saturation knee.

Chapter 1's 2^4 screen showed strong curvature in non-uniformity, so a linear model is
not good enough near the knee. Here a face-centred central composite design (CCD) is run
on the three knobs that matter (TMA pulse, H2O purge, temperature), a full quadratic
model is fitted for each response, and a Derringer-Suich desirability function finds the
best compromise between throughput and uniformity. A confirmation run with the full
simulator then checks the model's prediction, as you would on a real tool."""
from __future__ import annotations
import itertools
import numpy as np
from .reactor import Recipe, run, with_

FACTORS = {"tma_pulse_s": (0.14, 0.26), "purge2_s": (0.6, 1.8), "T_C": (200.0, 260.0)}


def decode(c):
    return {k: (lo + hi) / 2 + c[i] * (hi - lo) / 2 for i, (k, (lo, hi)) in enumerate(FACTORS.items())}


def ccd_points(n_center: int = 3):
    k = len(FACTORS)
    pts = list(itertools.product((-1, 1), repeat=k))
    for i in range(k):
        for s in (-1, 1):
            p = [0] * k; p[i] = s; pts.append(tuple(p))
    pts += [(0,) * k] * n_center
    return np.array(pts, float)


def quad_terms(C):
    C = np.atleast_2d(C)
    k = C.shape[1]
    cols = [np.ones(len(C))] + [C[:, i] for i in range(k)]
    cols += [C[:, i] * C[:, j] for i, j in itertools.combinations(range(k), 2)]
    cols += [C[:, i] ** 2 for i in range(k)]
    return np.column_stack(cols)


def fit(C, y):
    X = quad_terms(C)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ beta
    r2 = 1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2)
    return beta, r2


def predict(beta, C):
    return quad_terms(C) @ beta


def d_smaller(y, good, bad):
    return np.clip((bad - y) / (bad - good), 0, 1)


def d_larger(y, bad, good):
    return np.clip((y - bad) / (good - bad), 0, 1)


def run_rsm(base: Recipe, noise=(0.05, 0.002), seed: int = 0):
    rng = np.random.default_rng(seed)
    C = ccd_points()
    data = []
    for c in C:
        res = run(with_(base, **decode(c), purge1_s=1.2))
        data.append((np.log(max(res["nu_pct"], 0.05)) + rng.normal(0, noise[0]),
                     res["wph_10nm"], res["theta_min"] + rng.normal(0, noise[1])))
    data = np.array(data)
    models = {name: fit(C, data[:, j]) for j, name in enumerate(("log_nu", "wph", "theta_min"))}

    g = np.linspace(-1, 1, 25)
    grid = np.array(list(itertools.product(g, g, g)))
    nu = np.exp(predict(models["log_nu"][0], grid))
    wph = predict(models["wph"][0], grid)
    th = predict(models["theta_min"][0], grid)
    D = (d_smaller(nu, 0.5, 1.2) * d_larger(wph, 7.0, 11.0) * d_larger(th, 0.96, 0.99)) ** (1 / 3)
    i = int(np.argmax(D))
    best = decode(grid[i])
    confirm = run(with_(base, **best, purge1_s=1.2))
    return dict(C=C, data=data, models=models, best=best, D=float(D[i]),
                pred=dict(nu=float(nu[i]), wph=float(wph[i]), theta_min=float(th[i])),
                confirm=confirm, grid=grid, Dgrid=D)
