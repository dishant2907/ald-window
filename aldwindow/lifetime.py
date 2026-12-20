"""Chapter 3: chamber life. Ampoule depletion, valve wear, and three maintenance strategies.

Real-world problem: an ALD precursor ampoule delivers a steady dose for most of its life,
then delivery falls off as it nears empty. ALD valves also slow down as they wear. Both
cause under-dosing, which shows up as thin, non-uniform film on the far side of the wafer.
Fabs lose wafers when this is caught late, and lose money when parts are changed too early.

Three strategies are simulated over thousands of production wafers:
  A. Reactive: fixed recipe; metrology on every Nth wafer; stop and fix only after a
     wafer fails spec (unplanned downtime; wafers since the last good check are at risk).
  B. Run-to-run (R2R): EWMA controller adjusts the number of ALD cycles to hold mean
     thickness. It hides the slow GPC loss, but it cannot fix non-uniformity, so the
     failure still arrives and is masked until it does.
  C. Predictive: R2R plus FDC trend monitoring of the TMA pressure spike (ampoule) and the
     measured valve-open time (valve). A linear trend forecasts when each will cross its
     limit, and the part is changed in a planned stop before it does.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .reactor import Recipe, run, with_


@dataclass
class LifeConfig:
    ampoule_life_wafers: int = 2400     # wafers until the ampoule is empty
    knee_fill: float = 0.25             # delivery starts falling below this fill level
    valve_wear_s_per_wafer: float = 1.6e-5   # added opening delay per wafer
    heater_drift_C_per_wafer: float = 0.008  # wafer-temperature creep as chamber walls coat
    wet_clean_every: int = 2500              # scheduled wet clean resets the drift (all strategies)
    target_A: float = 100.0
    spec_pct: float = 2.0               # thickness spec, +/- %
    nu_spec_pct: float = 1.5
    measure_every: int = 10
    meas_noise_A: float = 0.3
    fdc_noise_frac: float = 0.01
    forecast_window: int = 150
    forecast_horizon: int = 120         # change the part if a crossing is forecast this soon
    n_wafers: int = 6000


def delivery_factor(fill: float, knee: float) -> float:
    return 1.0 if fill >= knee else max(0.0, (fill / knee) ** 0.6)


def _state_result(base: Recipe, factor: float, delay: float, dT: float = 0.0):
    f = round(factor, 2)
    d = round(delay / 0.004) * 0.004
    t = round(dT * 2) / 2
    return run(with_(base, tma_rate=base.tma_rate * f, valve_delay_s=d, T_C=base.T_C + t))


def critical_limits(base: Recipe, cfg: LifeConfig):
    """Lowest delivery factor and largest valve delay that still meet spec (with margin)."""
    f_crit = next(f for f in np.round(np.arange(1.0, 0.2, -0.01), 2)
                  if _state_result(base, f, 0)["nu_pct"] > 0.8 * cfg.nu_spec_pct)
    d_crit = next(d for d in np.arange(0, base.tma_pulse_s, 0.004)
                  if _state_result(base, 1.0, d)["nu_pct"] > 0.8 * cfg.nu_spec_pct)
    return f_crit, d_crit


def simulate(base: Recipe, strategy: str, cfg: LifeConfig = LifeConfig(), seed: int = 0):
    rng = np.random.default_rng(seed)
    f_crit, d_crit = critical_limits(base, cfg)
    p_nom = run(base)["p_tma_pa"]
    used, valve_age = 0, 0
    gpc_est = run(base)["gpc_mean"]
    cycles = int(np.ceil(cfg.target_A / gpc_est))
    log = dict(thick=[], nu=[], bad=[], cycles=[], fill=[], delay=[], p_fdc=[], events=[])
    p_hist, v_hist = [], []

    def requal(w_now, used_, valve_age_):
        """Qualification wafer after any intervention: measure the new growth rate and
        re-centre the cycle count (what a PSE does before releasing the chamber)."""
        fill_ = 1 - used_ / cfg.ampoule_life_wafers
        r_ = _state_result(base, delivery_factor(fill_, cfg.knee_fill),
                           valve_age_ * cfg.valve_wear_s_per_wafer,
                           (w_now % cfg.wet_clean_every) * cfg.heater_drift_C_per_wafer)
        g_ = r_["gpc_mean"] * (1 + rng.normal(0, 0.002))
        return g_, int(round(cfg.target_A / g_))

    for w in range(cfg.n_wafers):
        if w > 0 and w % cfg.wet_clean_every == 0:            # scheduled wet clean (all strategies)
            log["events"].append((w, "scheduled wet clean", None, None))
            gpc_est, cycles = requal(w, used, valve_age)
        fill = 1 - used / cfg.ampoule_life_wafers
        fac = delivery_factor(fill, cfg.knee_fill)
        delay = valve_age * cfg.valve_wear_s_per_wafer
        dT = (w % cfg.wet_clean_every) * cfg.heater_drift_C_per_wafer
        res = _state_result(base, fac, delay, dT)
        thick = cycles * res["gpc_mean"]
        bad = abs(thick - cfg.target_A) / cfg.target_A * 100 > cfg.spec_pct or res["nu_pct"] > cfg.nu_spec_pct
        p_meas = res["p_tma_pa"] * (1 + rng.normal(0, cfg.fdc_noise_frac))
        v_meas = res["valve_open_s"] + rng.normal(0, 0.002)
        for k, v in (("thick", thick), ("nu", res["nu_pct"]), ("bad", bad), ("cycles", cycles),
                     ("fill", fill), ("delay", delay), ("p_fdc", p_meas)):
            log[k].append(v)
        used += 1; valve_age += 1
        p_hist.append(p_meas); v_hist.append(v_meas)

        measured = (w % cfg.measure_every == 0)
        if measured:
            m_thick = thick + rng.normal(0, cfg.meas_noise_A)
            fails = (abs(m_thick - cfg.target_A) / cfg.target_A * 100 > cfg.spec_pct
                     or res["nu_pct"] + rng.normal(0, 0.05) > cfg.nu_spec_pct)
            if fails:
                # unplanned stop: engineer troubleshoots and replaces whatever is worn;
                # if no part is worn, the recipe is re-centred on the measured growth rate
                log["events"].append((w, "unplanned", fill, delay))
                part = False
                if fac < 1.0: used, part = 0, True
                if delay > 0.5 * d_crit: valve_age, part = 0, True
                if part:
                    p_hist, v_hist = [], []
                gpc_est, cycles = requal(w + 1, used, valve_age)
                continue
            if strategy in ("B", "C"):                      # EWMA R2R on cycle count
                g = m_thick / cycles
                gpc_est = 0.3 * g + 0.7 * gpc_est
                cycles = int(round(cfg.target_A / gpc_est))

        if strategy == "C" and len(p_hist) >= cfg.forecast_window:
            x = np.arange(cfg.forecast_window)
            for kind, hist, lim, now in (("ampoule", p_hist, p_nom * f_crit, None),
                                         ("valve", v_hist, base.tma_pulse_s - d_crit, None)):
                y = np.array(hist[-cfg.forecast_window:])
                slope, icpt = np.polyfit(x, y, 1)
                fut = icpt + slope * (x[-1] + cfg.forecast_horizon)
                if slope < 0 and fut < lim:
                    log["events"].append((w, f"planned {kind}", fill, delay))
                    if kind == "ampoule": used = 0
                    else: valve_age = 0
                    p_hist, v_hist = [], []
                    gpc_est, cycles = requal(w + 1, used, valve_age)
                    break
    for k in ("thick", "nu", "bad", "cycles", "fill", "delay", "p_fdc"):
        log[k] = np.array(log[k])
    ev = log["events"]
    ampoule_changes = [e for e in ev if e[1] == "planned ampoule" or (e[1] == "unplanned" and e[2] is not None and e[2] < cfg.knee_fill)]
    summary = dict(
        strategy=strategy, out_of_spec=int(log["bad"].sum()),
        unplanned=sum(e[1] == "unplanned" for e in ev),
        planned=sum(e[1].startswith("planned") for e in ev),
        avg_fill_at_change=float(np.mean([e[2] for e in ampoule_changes])) if ampoule_changes else np.nan,
        f_crit=f_crit, d_crit=d_crit)
    return log, summary
