"""Chapter 3: chamber life over 6,000 production wafers; reactive vs R2R vs predictive
maintenance (SIMULATED).   python ch3_chamber_life.py"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from aldwindow.reactor import Recipe
from aldwindow.lifetime import simulate, LifeConfig

os.makedirs("figures", exist_ok=True); os.makedirs("results", exist_ok=True)
base = Recipe(tma_pulse_s=0.20, purge1_s=1.2, purge2_s=1.2)
cfg = LifeConfig()
names = {"A": "Reactive (fix after failure)", "B": "Run-to-run control only", "C": "R2R + predictive (FDC trends)"}
out = {s: simulate(base, s, cfg) for s in "ABC"}

fig, axs = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
for ax, s in zip(axs, "ABC"):
    log, sm = out[s]
    w = np.arange(len(log["thick"]))
    ax.plot(w, (log["thick"] - cfg.target_A) / cfg.target_A * 100, lw=0.6, label="thickness error (%)")
    ax.plot(w, log["nu"], lw=0.6, label="non-uniformity (%)")
    ax.axhline(cfg.spec_pct, color="k", ls=":", lw=0.8); ax.axhline(-cfg.spec_pct, color="k", ls=":", lw=0.8)
    ax.axhline(cfg.nu_spec_pct, color="tab:orange", ls="--", lw=0.8)
    for e in log["events"]:
        col = {"unplanned": "red"}.get(e[1], "green" if e[1].startswith("planned") else "gray")
        ax.axvline(e[0], color=col, lw=1.0, alpha=0.8)
    bad = np.where(log["bad"])[0]
    ax.plot(bad, np.zeros_like(bad) - 3.5, "rx", ms=5)
    ax.set_ylim(-4, 4)
    ax.set_title(f"{names[s]}: {sm['out_of_spec']} wafers out of spec, {sm['unplanned']} unplanned stops, "
                 f"{sm['planned']} planned part changes", fontsize=9)
axs[0].legend(fontsize=8, loc="upper left")
axs[-1].set_xlabel("production wafer")
fig.suptitle("Chamber life (SIMULATED): red = unplanned stop, green = planned change, gray = scheduled wet clean, x = bad wafer",
             fontsize=9)
fig.tight_layout(); fig.savefig("figures/ch3_chamber_life.png", dpi=130); plt.close(fig)

f_crit, d_crit = out["A"][1]["f_crit"], out["A"][1]["d_crit"]
L = ["# Chapter 3 results (ALL SIMULATED, not calibrated to any tool)\n",
     f"{cfg.n_wafers} production wafers; ampoule life {cfg.ampoule_life_wafers} wafers; valve wear "
     f"{cfg.valve_wear_s_per_wafer*1e3:.3f} ms per wafer; heater creep {cfg.heater_drift_C_per_wafer} C per wafer "
     f"between wet cleans (every {cfg.wet_clean_every} wafers). Metrology on 1 wafer in {cfg.measure_every}.",
     f"Limits found from the simulator: delivery must stay above {f_crit:.0%} of nominal and valve delay below "
     f"{d_crit*1e3:.0f} ms to keep NU under {0.8*cfg.nu_spec_pct:.1f}%.\n",
     "| Strategy | Wafers out of spec | Unplanned stops | Planned part changes | Ampoule fill left at change |",
     "|---|---|---|---|---|"]
for s in "ABC":
    sm = out[s][1]
    L.append(f"| {names[s]} | {sm['out_of_spec']} | {sm['unplanned']} | {sm['planned']} | {sm['avg_fill_at_change']:.0%} |")
L.append("\nTakeaways: run-to-run control removes nuisance stops from slow drift but also hides the "
         "early signs of under-dosing, so failures arrive later and more wafers are hit. Trending tool "
         "sensors (TMA pressure spike, valve open time) forecasts the failure and turns it into a planned "
         "part change, with nearly the same precursor use.")
with open("results/ch3_summary.md", "w") as fh:
    fh.write("\n".join(L) + "\n")
print("\n".join(L))
