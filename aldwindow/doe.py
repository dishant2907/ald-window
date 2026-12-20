"""2^4 full-factorial DOE with centre points, OLS effect estimates (written out by hand),
and a constrained recipe optimisation for throughput."""
from __future__ import annotations
import itertools
import numpy as np
from .reactor import Recipe, run, with_
from .conformality import step_coverage

FACTORS = {  # name: (low, high)
    "tma_pulse_s": (0.08, 0.22),
    "purge1_s": (0.6, 2.0),
    "purge2_s": (0.6, 2.0),
    "T_C": (175.0, 275.0),
}


def decode(coded: dict) -> dict:
    return {k: (lo + hi) / 2 + coded[k] * (hi - lo) / 2 for k, (lo, hi) in FACTORS.items()}


def run_doe(base: Recipe, n_center: int = 3, noise=(0.004, 0.05), seed: int = 0):
    rng = np.random.default_rng(seed)
    names = list(FACTORS)
    design = [dict(zip(names, lv)) for lv in itertools.product((-1, 1), repeat=len(names))]
    design += [dict.fromkeys(names, 0) for _ in range(n_center)]
    runs = []
    for d in design:
        res = run(with_(base, **decode(d)))
        gpc = res["gpc_mean"] * (1 + rng.normal(0, noise[0]))       # measurement noise
        nu = max(0.0, res["nu_pct"] + rng.normal(0, noise[1]))
        runs.append(dict(**d, gpc=gpc, nu=nu, cycle=res["cycle_s"]))
    return runs


def fit_effects(runs: list, response: str):
    """OLS on coded factors with main effects and 2-factor interactions."""
    names = list(FACTORS)
    terms = names + [f"{a}*{b}" for a, b in itertools.combinations(names, 2)]
    X = []
    for r in runs:
        row = [1.0] + [r[n] for n in names] + [r[a] * r[b] for a, b in itertools.combinations(names, 2)]
        X.append(row)
    X, y = np.array(X), np.array([r[response] for r in runs])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = len(y) - X.shape[1]
    s2 = resid @ resid / dof
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    effects = {t: (2 * b, 2 * e) for t, b, e in zip(terms, beta[1:], se[1:])}   # effect = 2*coef
    fact = [r[response] for r in runs if any(r[n] != 0 for n in names)]
    cent = [r[response] for r in runs if all(r[n] == 0 for n in names)]
    curvature = float(np.mean(cent) - np.mean(fact))
    return effects, curvature


def optimise(base: Recipe, AR: float = 20.0, min_sat: float = 0.98, max_nu: float = 1.0,
             min_sc: float = 0.95, temps=(200.0, 225.0, 250.0)):
    """Highest throughput (wafers/hour for a 10 nm film) that keeps every site saturated, non-uniformity <= max_nu and
    trench step coverage >= min_sc. Full simulator is used for every candidate."""
    best = None
    pulses = np.round(np.arange(0.06, 0.32, 0.02), 3)
    purges = np.round(np.arange(0.4, 2.61, 0.2), 2)
    for T in temps:
        for p in pulses:
            r0 = with_(base, T_C=T, tma_pulse_s=p, purge1_s=3.0, purge2_s=3.0)
            res0 = run(r0)
            if res0["theta_min"] < min_sat:
                continue
            sc = step_coverage(AR, p, res0["p_tma_pa"], T)
            if sc < min_sc:
                continue
            for p1 in purges:
                for p2 in purges:
                    r = with_(r0, purge1_s=p1, purge2_s=p2)
                    res = run(r)
                    if res["nu_pct"] <= max_nu and (best is None or res["wph_10nm"] > best[1]["wph_10nm"]):
                        best = (r, res, sc)
            break   # shortest passing pulse at this temperature is enough
    return best
