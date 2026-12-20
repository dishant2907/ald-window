"""Chapter 2a: the product-wafer loading problem.

Recipes are often qualified on blanket (unpatterned) monitor wafers. A patterned product
wafer, for example a 3D NAND or DRAM layer with deep holes, can have tens of times more
surface area. The same TMA dose is then used up before it reaches the far side of the
wafer, so a recipe that passes qualification under-doses product. This module finds how
much more dose a patterned wafer needs and compares two fixes: a longer pulse, or a
higher precursor delivery rate."""
from __future__ import annotations
import numpy as np
from .reactor import Recipe, run, with_


def min_pulse_for_saturation(r: Recipe, target: float = 0.98, hi: float = 8.0) -> float:
    """Shortest TMA pulse giving >= target coverage at every on-wafer site (bisection)."""
    if run(with_(r, tma_pulse_s=hi))["theta_min"] < target:
        return np.inf
    lo = 0.01
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        if run(with_(r, tma_pulse_s=round(mid, 3)))["theta_min"] >= target:
            hi = mid
        else:
            lo = mid
    return round(hi, 3)


def loading_study(base: Recipe, aefs=(1, 5, 20, 50), dose_boost: float = 2.0):
    rows = []
    for aef in aefs:
        r = with_(base, aef=float(aef))
        qual = run(r)                                     # blanket-qualified recipe on this wafer
        p_long = min_pulse_for_saturation(r)
        p_boost = min_pulse_for_saturation(with_(r, tma_rate=base.tma_rate * dose_boost))
        res_long = run(with_(r, tma_pulse_s=p_long)) if np.isfinite(p_long) else None
        res_boost = run(with_(r, tma_pulse_s=p_boost, tma_rate=base.tma_rate * dose_boost)) if np.isfinite(p_boost) else None
        rows.append(dict(aef=aef, qual_theta_min=qual["theta_min"], qual_nu=qual["nu_pct"],
                         qual_gpc=qual["gpc_mean"], pulse_long=p_long,
                         wph_long=res_long["wph_10nm"] if res_long else np.nan,
                         pulse_boost=p_boost,
                         wph_boost=res_boost["wph_10nm"] if res_boost else np.nan,
                         map_qual=qual["gpc_map"]))
    return rows
