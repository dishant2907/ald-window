"""Equipment faults, their wafer-map signatures, and a simple signature-matching
diagnoser (the same logic a field engineer uses: 'which subsystem leaves this
fingerprint on the wafer?')."""
from __future__ import annotations
import numpy as np
from .reactor import Recipe, run, with_

FAULTS = {
    "cold TMA ampoule (under-dose)": lambda r, s: with_(r, tma_rate=r.tma_rate * (1 - 0.45 * s)),
    "slow ALD valve (short effective pulse)": lambda r, s: with_(r, valve_delay_s=0.06 * s),
    "degraded pump (slow purge)": lambda r, s: with_(r, pump_factor=1 - 0.6 * s),
    "edge heater zone drift": lambda r, s: with_(r, edge_offset_C=r.edge_offset_C - 40 * s),
}
# Wafer metrology features (from the 49-site thickness map)
METRO = ["gpc_mean", "nu_pct", "inlet_exhaust_pct", "center_edge_pct"]
METRO_SCALE = [0.01, 0.3, 1.0, 1.0]           # A, %, %, %  (typical measurement noise)
# Tool sensor (FDC) features
FDC = ["p_tma_pa", "valve_open_s", "tau_s", "edge_tc_offset_C"]
FDC_SCALE = [0.1, 0.005, 0.01, 1.0]


def signature(base: dict, res: dict, use_fdc: bool = True) -> np.ndarray:
    feats = METRO + (FDC if use_fdc else [])
    scale = np.array(METRO_SCALE + (FDC_SCALE if use_fdc else []))
    return np.array([res[f] - base[f] for f in feats]) / scale


def fault_library(recipe: Recipe, use_fdc: bool = True) -> dict:
    base = run(recipe)
    return {name: signature(base, run(f(recipe, 1.0)), use_fdc) for name, f in FAULTS.items()}


def diagnose(sig: np.ndarray, library: dict, min_cos: float = 0.8):
    # Detection: is the signature bigger than noise? (99% chi-square on noise-scaled features)
    from scipy.stats import chi2
    if np.linalg.norm(sig) < np.sqrt(chi2.ppf(0.99, len(sig))):
        return "no fault detected", 0.0
    best, best_cos = None, -1.0
    for name, ref in library.items():
        cos = float(sig @ ref / (np.linalg.norm(sig) * np.linalg.norm(ref) + 1e-12))
        if cos > best_cos:
            best, best_cos = name, cos
    return (best if best_cos >= min_cos else "unknown"), best_cos


def evaluate(recipe: Recipe, n_per_fault: int = 10, seed: int = 0, use_fdc: bool = True):
    """Diagnose randomly-sized faults plus healthy wafers. Returns rows of
    (truth, severity, prediction, cosine) and the accuracy."""
    rng = np.random.default_rng(seed)
    lib = fault_library(recipe, use_fdc)
    base = run(recipe)
    nfeat = len(next(iter(lib.values())))
    rows = []
    for name, f in FAULTS.items():
        for _ in range(n_per_fault):
            sev = rng.uniform(0.4, 1.2)
            sig = signature(base, run(f(recipe, sev)), use_fdc) + rng.normal(0, 1, nfeat)  # noise
            pred, cos = diagnose(sig, lib)
            rows.append((name, round(sev, 2), pred, round(cos, 3)))
    for _ in range(n_per_fault):
        pred, cos = diagnose(rng.normal(0, 1, nfeat), lib)
        rows.append(("no fault detected", 0.0, pred, round(cos, 3)))
    acc = np.mean([t == p for t, _, p, _ in rows])
    return rows, float(acc)
