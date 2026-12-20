"""Cross-flow single-wafer ALD chamber model (300 mm wafer).

Geometry: a 30 cm x 30 cm channel, 1 cm gap, gas flows along x from inlet to exhaust.
The TMA pulse is solved on a 2D grid: precursor is consumed by unsaturated surface sites
as it travels, so downstream sites see less precursor (depletion). Each cycle:
  GPC(x,y) = coverage * GPC_sat(T)  +  parasitic CVD from imperfect purges
                                     +  TMA decomposition at high temperature
"""
from __future__ import annotations
from dataclasses import dataclass, replace, asdict
from functools import lru_cache
import numpy as np
from . import physics as ph

WIDTH, LENGTH, GAP = 0.30, 0.30, 0.01      # m
WAFER_R = 0.150
NX = NY = 60
VALVE_OVERHEAD = 0.02                      # s per valve action


@dataclass(frozen=True)
class Recipe:
    T_C: float = 200.0            # heater setpoint
    edge_offset_C: float = 0.0    # edge-zone offset (two-zone heater)
    tma_pulse_s: float = 0.20
    purge1_s: float = 2.0
    h2o_pulse_s: float = 0.05
    purge2_s: float = 2.0
    pressure_torr: float = 1.0
    n2_sccm: float = 300.0
    tma_rate: float = 3.5e18      # TMA delivery, molecules/s (set by ampoule T and carrier)
    volume_L: float = 1.5         # chamber + plumbing volume
    pump_factor: float = 1.0      # 1 = healthy pump, <1 = degraded
    valve_delay_s: float = 0.0    # slow ALD valve opening
    aef: float = 1.0              # area enhancement factor: 1 = blanket wafer, >1 = patterned product wafer

    def dict(self):
        return asdict(self)


# --- grid ---------------------------------------------------------------------------
xc = (np.arange(NX) + 0.5) / NX * LENGTH - LENGTH / 2        # m, inlet at -0.15
yc = (np.arange(NY) + 0.5) / NY * WIDTH - WIDTH / 2
XX, YY = np.meshgrid(xc, yc, indexing="xy")                   # shape (NY, NX)
RR = np.hypot(XX, YY)
ON_WAFER = RR <= WAFER_R
CELL_AREA = (LENGTH / NX) * (WIDTH / NY)


def temperature_map(r: Recipe) -> np.ndarray:
    rho = np.clip(RR / WAFER_R, 0, 1.2)
    return r.T_C + r.edge_offset_C * rho ** 2 - 3.0 * rho ** 4   # natural edge loss ~3 C


def gas_flow_m3s(r: Recipe) -> float:
    T = r.T_C + 273.15
    return r.n2_sccm * 1e-6 / 60 * (760 / r.pressure_torr) * (T / 273.15)


def inlet_tma_pressure_pa(r: Recipe) -> float:
    """Partial pressure of TMA at the inlet during the pulse."""
    return r.tma_rate / gas_flow_m3s(r) * ph.KB * (r.T_C + 273.15)


def purge_tau(r: Recipe) -> float:
    return r.volume_L * 1e-3 / (gas_flow_m3s(r) * r.pump_factor)


@lru_cache(maxsize=4096)
def _coverage(pulse_eff: float, T_C: float, edge: float, tma_rate: float, pressure: float,
              n2: float, aef: float = 1.0) -> np.ndarray:
    """Coverage map after one TMA pulse. A patterned wafer (aef > 1) has aef times more
    sites per unit wafer area; its effective capture probability rises to min(1, s*aef)
    because molecules bounce around inside features before escaping."""
    dt = max(1e-3, pulse_eff / 1500)
    r = Recipe(T_C=T_C, edge_offset_C=edge, tma_rate=tma_rate, pressure_torr=pressure, n2_sccm=n2)
    Tm = temperature_map(r)
    s = np.minimum(1.0, ph.sticking(Tm) * aef)
    theta = np.zeros((NY, NX))
    q = gas_flow_m3s(r)
    supply_row = r.tma_rate / NY                    # molecules/s per row
    vol_flow_row = q / NY
    steps = int(round(pulse_eff / dt))
    for _ in range(steps):
        remaining = np.full(NY, supply_row)
        for i in range(NX):
            p = remaining / vol_flow_row * ph.KB * (Tm[:, i] + 273.15)
            rate = s[:, i] * ph.hk_flux(p, Tm[:, i] + 273.15) * (1 - theta[:, i]) * CELL_AREA
            used = np.minimum(rate, remaining)
            theta[:, i] = np.minimum(1.0, theta[:, i] + used * dt / (ph.N0 * CELL_AREA * aef))
            remaining = remaining - used
    return theta


def cycle_time(r: Recipe) -> float:
    return r.tma_pulse_s + r.purge1_s + r.h2o_pulse_s + r.purge2_s + 4 * VALVE_OVERHEAD


def residual_fractions(r: Recipe) -> tuple[float, float]:
    tau = purge_tau(r)
    tma = np.exp(-r.purge1_s / tau)
    h2o = np.exp(-r.purge2_s / tau) + 0.1 * np.exp(-r.purge2_s / ph.h2o_desorption_tau(r.T_C))
    return float(tma), float(h2o)


def run(r: Recipe) -> dict:
    pulse_eff = max(0.0, r.tma_pulse_s - r.valve_delay_s)
    theta = _coverage(round(pulse_eff, 4), r.T_C, r.edge_offset_C, r.tma_rate,
                      r.pressure_torr, r.n2_sccm, r.aef)
    Tm = temperature_map(r)
    gpc = theta * ph.gpc_saturated(Tm)
    tma_res, h2o_res = residual_fractions(r)
    parasitic = 3.0 * (tma_res + h2o_res) * np.exp(-(XX + LENGTH / 2) / 0.10)   # near inlet
    p_ratio = inlet_tma_pressure_pa(r) / inlet_tma_pressure_pa(Recipe())
    decomp = ph.tma_decomposition(Tm, pulse_eff, p_ratio)
    gpc = gpc + parasitic + decomp
    w = gpc[ON_WAFER]
    sites = sample_49(gpc)
    out = dict(
        gpc_map=np.where(ON_WAFER, gpc, np.nan), theta_min=float(theta[ON_WAFER].min()),
        gpc_mean=float(sites.mean()), nu_pct=float(sites.std(ddof=1) / sites.mean() * 100),
        sites=sites, cycle_s=cycle_time(r), tma_residual=tma_res, h2o_residual=h2o_res,
        p_tma_pa=inlet_tma_pressure_pa(r), tau_s=purge_tau(r),
        # FDC-style tool sensor readbacks (what the tool itself logs each cycle)
        valve_open_s=pulse_eff, edge_tc_offset_C=r.edge_offset_C,
        inlet_exhaust_pct=float((gpc_at(gpc, -0.13, 0) - gpc_at(gpc, 0.13, 0)) / w.mean() * 100),
        center_edge_pct=float((gpc_at(gpc, 0, 0) - np.mean([gpc_at(gpc, 0, 0.14), gpc_at(gpc, 0, -0.14)])) / w.mean() * 100),
    )
    out["wph_10nm"] = wafers_per_hour(out, 100.0)
    return out


def gpc_at(gpc, x, y):
    i = int(np.clip(np.searchsorted(xc, x), 0, NX - 1))
    j = int(np.clip(np.searchsorted(yc, y), 0, NY - 1))
    return gpc[j, i]


def site_coords_49():
    pts = [(0.0, 0.0)]
    for rad, n in ((0.050, 8), (0.100, 16), (0.145, 24)):
        a = np.arange(n) * 2 * np.pi / n
        pts += list(zip(rad * np.cos(a), rad * np.sin(a)))
    return np.array(pts)


def sample_49(gpc):
    return np.array([gpc_at(gpc, x, y) for x, y in site_coords_49()])


def wafers_per_hour(res: dict, target_A: float, overhead_s: float = 90.0) -> float:
    cycles = np.ceil(target_A / res["gpc_mean"])
    return 3600.0 / (cycles * res["cycle_s"] + overhead_s)


def with_(r: Recipe, **kw) -> Recipe:
    return replace(r, **kw)
