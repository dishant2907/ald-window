"""Chapter 1: saturation, purge, temperature window, conformality, faults, DOE, throughput.
   python ch1_window.py  -> figures/ and results/summary.md
All results are SIMULATED (model not calibrated to any commercial tool)."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from aldwindow.reactor import Recipe, run, with_, XX, YY, site_coords_49
from aldwindow import physics as ph
from aldwindow.conformality import trench_coverage, pulse_for_coverage, step_coverage
from aldwindow.faults import FAULTS, evaluate
from aldwindow.doe import run_doe, fit_effects, optimise, FACTORS

os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)
base = Recipe()
L = []  # summary lines

# 1. Saturation curves -------------------------------------------------------------------
pulses = np.array([0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.25, 0.30])
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for T in (150, 200, 250):
    res = [run(with_(base, T_C=T, tma_pulse_s=p)) for p in pulses]
    ax[0].plot(pulses * 1e3, [r["gpc_mean"] for r in res], "o-", label=f"{T} C")
    ax[1].semilogy(pulses * 1e3, [max(r["nu_pct"], 1e-2) for r in res], "o-", label=f"{T} C")
    sat = next((p for p, r in zip(pulses, res) if r["theta_min"] >= 0.98), None)
    L.append(f"- {T} C: every 49-site location reaches 98% saturation at a TMA pulse of "
             f"{sat*1e3:.0f} ms" if sat else f"- {T} C: not saturated within 300 ms")
ax[0].set(xlabel="TMA pulse (ms)", ylabel="mean GPC (A/cycle)", title="Saturation curve")
ax[1].set(xlabel="TMA pulse (ms)", ylabel="49-site non-uniformity (1 sigma %)", title="Uniformity vs dose")
ax[1].axhline(1.0, color="k", ls="--", lw=1)
for a in ax: a.legend()
fig.suptitle("SIMULATED thermal ALD Al$_2$O$_3$ (TMA/H$_2$O), cross-flow 300 mm chamber", fontsize=10)
fig.tight_layout(); fig.savefig("figures/01_saturation.png", dpi=130); plt.close(fig)

# 2. Purge curves (water is sticky at low T) -----------------------------------------------
purges = np.round(np.arange(0.2, 4.01, 0.2), 2)
fig, ax = plt.subplots(figsize=(6, 3.8))
for T in (125, 200, 275):
    ax.semilogy(purges, [max(run(with_(base, T_C=T, purge1_s=3.0, purge2_s=p))["nu_pct"], 1e-2) for p in purges],
                "o-", label=f"H$_2$O purge, {T} C")
ax.semilogy(purges, [max(run(with_(base, purge1_s=p, purge2_s=3.0))["nu_pct"], 1e-2) for p in purges],
            "k^--", label="TMA purge, 200 C")
ax.axhline(1.0, color="gray", ls=":")
ax.set(xlabel="purge time (s)", ylabel="non-uniformity (1 sigma %)", title="Purge requirement (SIMULATED)")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig("figures/02_purge.png", dpi=130); plt.close(fig)

# 3. ALD temperature window -------------------------------------------------------------------
Ts = np.arange(100, 381, 10)
long = [run(with_(base, T_C=T, tma_pulse_s=0.3, purge1_s=6, purge2_s=6))["gpc_mean"] for T in Ts]
short = [run(with_(base, T_C=T, tma_pulse_s=0.3, purge1_s=1.0, purge2_s=1.0))["gpc_mean"] for T in Ts]
fig, ax = plt.subplots(figsize=(6, 3.8))
ax.plot(Ts, long, "o-", label="long purges (6 s)")
ax.plot(Ts, short, "s--", label="short purges (1 s)")
ax.plot(Ts, ph.gpc_saturated(Ts), "k:", label="ideal saturated GPC")
ax.set(xlabel="temperature (C)", ylabel="GPC (A/cycle)", title="ALD temperature window (SIMULATED)")
ax.legend(); fig.tight_layout(); fig.savefig("figures/03_window.png", dpi=130); plt.close(fig)
i_min = int(np.argmin(long))
L.append(f"- GPC with long purges: {long[list(Ts).index(200)]:.2f} A/cycle at 200 C, "
         f"{long[list(Ts).index(300)]:.2f} at 300 C; minimum {long[i_min]:.2f} at {Ts[i_min]} C, then rises to "
         f"{long[-1]:.2f} at {Ts[-1]} C as TMA decomposition adds CVD-like growth (upper edge of the window)")
L.append(f"- With 1 s purges, GPC at 100 C is {short[0]:.2f} vs {long[0]:.2f} with 6 s purges "
         f"(leftover water causes CVD-like growth)")

# 4. Conformality ----------------------------------------------------------------------------
p_pa = run(base)["p_tma_pa"]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for AR in (10, 30, 60, 100):
    th = trench_coverage(AR, 0.2, p_pa)
    ax[0].plot(np.linspace(0, 1, len(th)), th, label=f"AR {AR}:1")
ax[0].set(xlabel="normalised depth (0 = top)", ylabel="site coverage after one 200 ms pulse",
          title="Coverage down a 100 nm trench")
ax[0].legend()
ARs = np.array([5, 10, 20, 30, 50, 70, 100, 150])
need = np.array([pulse_for_coverage(a, p_pa) for a in ARs])
ax[1].loglog(ARs, need * 1e3, "o-")
slope = np.polyfit(np.log(ARs[-4:]), np.log(need[-4:]), 1)[0]
ax[1].set(xlabel="aspect ratio", ylabel="pulse for 95% bottom coverage (ms)",
          title=f"Required exposure (high-AR slope {slope:.2f})")
fig.suptitle("SIMULATED Knudsen-diffusion / reaction model", fontsize=10)
fig.tight_layout(); fig.savefig("figures/04_conformality.png", dpi=130); plt.close(fig)
L.append(f"- Pulse needed for 95% bottom coverage rises from {need[1]*1e3:.0f} ms at AR 10 to "
         f"{need[-1]*1e3:.0f} ms at AR 150; log-log slope at high AR = {slope:.2f} (theory approaches 2)")

# 5. Fault wafer maps ---------------------------------------------------------------------------
fig, axs = plt.subplots(1, 5, figsize=(16, 3.4))
cases = [("healthy", base)] + [(n, f(base, 1.0)) for n, f in FAULTS.items()]
for ax, (name, r) in zip(axs, cases):
    res = run(r)
    im = ax.pcolormesh(XX * 1e3, YY * 1e3, res["gpc_map"], shading="auto", cmap="viridis")
    s = site_coords_49() * 1e3
    ax.plot(s[:, 0], s[:, 1], "w.", ms=3)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"{name}\nmean {res['gpc_mean']:.2f} A, NU {res['nu_pct']:.1f}%", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046)
fig.suptitle("SIMULATED GPC wafer maps (gas flows left to right; white dots = 49 metrology sites)", fontsize=10)
fig.tight_layout(); fig.savefig("figures/05_fault_maps.png", dpi=130); plt.close(fig)

rows_m, acc_m = evaluate(base, n_per_fault=10, use_fdc=False)
rows_f, acc_f = evaluate(base, n_per_fault=10, use_fdc=True)
L.append(f"- Fault diagnosis on 50 simulated wafers (4 faults x 10 random severities + 10 healthy): "
         f"{acc_m:.0%} correct using wafer metrology only, {acc_f:.0%} when tool sensor (FDC) "
         f"readbacks are added. Under-dose and slow-valve faults leave the same wafer fingerprint; "
         f"only tool sensors tell them apart.")

# 6. DOE ---------------------------------------------------------------------------------------
runs = run_doe(base)
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
for ax, resp, lab in zip(axs, ("gpc", "nu"), ("mean GPC (A/cycle)", "non-uniformity (%)")):
    eff, curv = fit_effects(runs, resp)
    items = sorted(eff.items(), key=lambda kv: abs(kv[1][0]))
    ax.barh([k for k, _ in items], [v[0] for _, v in items], xerr=[2 * v[1] for _, v in items], color="tab:blue")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_title(f"Effects on {lab}\ncentre-point curvature = {curv:+.3f}", fontsize=9)
    ax.tick_params(labelsize=7)
    top = sorted(eff.items(), key=lambda kv: -abs(kv[1][0]))[:3]
    L.append(f"- DOE ({resp}): largest effects " + ", ".join(f"{k} {v[0]:+.3f}" for k, v in top)
             + f"; curvature {curv:+.3f}")
fig.suptitle("2^4 full factorial + 3 centre points (SIMULATED, with measurement noise)", fontsize=10)
fig.tight_layout(); fig.savefig("figures/06_doe_effects.png", dpi=130); plt.close(fig)

# 7. Recipe optimisation for throughput --------------------------------------------------------
start = with_(base, tma_pulse_s=0.30, purge1_s=3.0, purge2_s=3.0)
r0 = run(start)
best_r, best, sc = optimise(base)
L.append(f"- Conservative starting recipe (200 C, 300 ms TMA, 3 s purges): cycle {r0['cycle_s']:.2f} s, "
         f"{r0['wph_10nm']:.1f} wafers/h for 10 nm")
L.append(f"- Optimised recipe ({best_r.T_C:.0f} C, {best_r.tma_pulse_s*1e3:.0f} ms TMA, purges "
         f"{best_r.purge1_s:.1f}/{best_r.purge2_s:.1f} s): cycle {best['cycle_s']:.2f} s, "
         f"{best['wph_10nm']:.1f} wafers/h, NU {best['nu_pct']:.2f}%, min saturation {best['theta_min']:.3f}, "
         f"step coverage {sc:.3f} at AR 20:1, GPC {best['gpc_mean']:.2f} A/cycle")

with open("results/summary.md", "w") as fh:
    fh.write("# ALD-Window results (ALL SIMULATED, not calibrated to any tool)\n\n" + "\n".join(L) + "\n")
with open("results/fault_diagnosis.csv", "w") as fh:
    fh.write("truth,severity,prediction_metrology_only,prediction_with_fdc\n")
    for (t, s, pm, _), (_, _, pf, _) in zip(rows_m, rows_f):
        fh.write(f"{t},{s},{pm},{pf}\n")
print("\n".join(L))
