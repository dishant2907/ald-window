"""Step coverage in a high-aspect-ratio trench.

1D model along the trench depth z: TMA diffuses in by Knudsen diffusion (molecules hit
walls more often than each other) and is consumed by unsaturated wall sites:
    D_K d2c/dz2 = (2/w) * s * (1 - theta) * (v/4) * c
The concentration profile is solved quasi-steadily (diffusion is much faster than
surface filling), then coverage is advanced in time. Sites saturate from the top down,
so the bottom of deep trenches needs much more exposure (Gordon et al., 2003, show the
required exposure grows roughly with aspect ratio squared)."""
from __future__ import annotations
import numpy as np
from scipy.linalg import solve_banded
from . import physics as ph


def trench_coverage(AR: float, pulse_s: float, p_pa: float, T_C: float = 200.0,
                    width_m: float = 100e-9, n: int = 200, n_steps: int = 1500) -> np.ndarray:
    T = T_C + 273.15
    v = ph.mean_speed(T)
    D = width_m * v / 3.0
    L = AR * width_m
    dz = L / n
    s = float(ph.sticking(T_C))
    c0 = p_pa / (ph.KB * T)
    theta = np.zeros(n)
    dt = pulse_s / n_steps
    for _ in range(n_steps):
        a = (2 / width_m) * s * (1 - theta) * v / 4
        ab = np.zeros((3, n))
        ab[0, 1:] = D / dz ** 2              # upper diagonal
        ab[1, :] = -2 * D / dz ** 2 - a      # main diagonal
        ab[2, :-1] = D / dz ** 2             # lower diagonal
        ab[0, 1] = D / dz ** 2
        ab[2, n - 2] = 2 * D / dz ** 2       # zero-flux bottom (mirror node)
        rhs = np.zeros(n)
        rhs[0] = -D / dz ** 2 * c0           # fixed concentration at the opening
        c = np.maximum(solve_banded((1, 1), ab, rhs), 0)
        theta = 1 - (1 - theta) * np.exp(-s * c * v / 4 / ph.N0 * dt)
    return theta


def step_coverage(AR, pulse_s, p_pa, T_C=200.0, **kw) -> float:
    th = trench_coverage(AR, pulse_s, p_pa, T_C, **kw)
    return float(th[-1] / max(th[0], 1e-12))


def pulse_for_coverage(AR, p_pa, target=0.95, T_C=200.0, lo=1e-3, hi=200.0) -> float:
    """Shortest pulse (s) giving bottom coverage >= target (bisection on log scale)."""
    if trench_coverage(AR, hi, p_pa, T_C)[-1] < target:
        return np.inf
    for _ in range(30):
        mid = np.sqrt(lo * hi)
        if trench_coverage(AR, mid, p_pa, T_C, n_steps=600)[-1] >= target:
            hi = mid
        else:
            lo = mid
    return hi
