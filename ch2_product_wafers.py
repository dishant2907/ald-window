"""Chapter 2: product-wafer loading and response-surface recipe optimisation (SIMULATED).
   python ch2_product_wafers.py  -> figures/ch2_*.png, results/ch2_summary.md"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from aldwindow.reactor import Recipe, XX, YY
from aldwindow.loading import loading_study
from aldwindow.rsm import run_rsm, FACTORS, decode

os.makedirs("figures", exist_ok=True); os.makedirs("results", exist_ok=True)
qual = Recipe(tma_pulse_s=0.20, purge1_s=1.2, purge2_s=1.2)
L = ["# Chapter 2 results (ALL SIMULATED, not calibrated to any tool)\n",
     "## 2a. Product-wafer loading",
     f"Recipe qualified on blanket wafers: {qual.T_C:.0f} C, {qual.tma_pulse_s*1e3:.0f} ms TMA, "
     f"{qual.purge1_s:.1f}/{qual.purge2_s:.1f} s purges.\n",
     "| Area enhancement (product vs blanket) | Blanket recipe on this wafer: min saturation / NU | "
     "Fix 1: longer pulse (ms) / wafers per h | Fix 2: 2x precursor delivery, pulse (ms) / wafers per h |",
     "|---|---|---|---|"]
rows = loading_study(qual)
for r in rows:
    L.append(f"| {r['aef']}x | {r['qual_theta_min']:.2f} / {r['qual_nu']:.1f}% | "
             f"{r['pulse_long']*1e3:.0f} / {r['wph_long']:.1f} | {r['pulse_boost']*1e3:.0f} / {r['wph_boost']:.1f} |")
L.append("\nTakeaway: a recipe that passes on blanket monitor wafers can badly under-dose a patterned "
         "product wafer. Raising precursor delivery recovers more throughput than simply lengthening the pulse.\n")

fig, axs = plt.subplots(1, len(rows) + 1, figsize=(4 * (len(rows) + 1), 3.6))
for ax, r in zip(axs, rows):
    im = ax.pcolormesh(XX * 1e3, YY * 1e3, r["map_qual"], shading="auto", cmap="viridis")
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"{r['aef']}x surface area\nNU {r['qual_nu']:.1f}%", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, label="GPC (A/cycle)")
ax = axs[-1]
a = [r["aef"] for r in rows]
ax.plot(a, [r["wph_long"] for r in rows], "o-", label="longer pulse")
ax.plot(a, [r["wph_boost"] for r in rows], "s-", label="2x delivery")
ax.set(xscale="log", xlabel="area enhancement", ylabel="wafers/h (10 nm)", title="Fix comparison")
ax.legend(fontsize=8)
fig.suptitle("Blanket-qualified recipe run on patterned wafers (SIMULATED; gas flows left to right)", fontsize=10)
fig.tight_layout(); fig.savefig("figures/ch2_loading.png", dpi=130); plt.close(fig)

# ---- 2b. RSM ------------------------------------------------------------------------------
R = run_rsm(Recipe())
c = R["confirm"]
L += ["## 2b. Response-surface optimisation (face-centred CCD, 17 runs, 3 factors)",
      "Model fit R^2: " + ", ".join(f"{k} {v[1]:.3f}" for k, v in R["models"].items()),
      f"Best compromise (desirability {R['D']:.2f}): TMA pulse {R['best']['tma_pulse_s']*1e3:.0f} ms, "
      f"H2O purge {R['best']['purge2_s']:.2f} s, {R['best']['T_C']:.0f} C.",
      f"Predicted: NU {R['pred']['nu']:.2f}%, {R['pred']['wph']:.2f} wafers/h, min saturation {min(R['pred']['theta_min'],1):.3f}.",
      f"Confirmation run (full simulator): NU {c['nu_pct']:.2f}%, {c['wph_10nm']:.2f} wafers/h, "
      f"min saturation {c['theta_min']:.3f}."]
with open("results/ch2_summary.md", "w") as fh:
    fh.write("\n".join(L) + "\n")
print("\n".join(L))

# desirability map over pulse x temperature at the best purge
best_c = np.array([(R["best"][k] - (lo + hi) / 2) / ((hi - lo) / 2) for k, (lo, hi) in FACTORS.items()])
g = R["grid"]; mask = np.isclose(g[:, 1], g[np.argmin(np.abs(g[:, 1] - best_c[1])), 1])
sub = g[mask]; D = R["Dgrid"][mask]
lo_p, hi_p = FACTORS["tma_pulse_s"]; lo_t, hi_t = FACTORS["T_C"]
P = (lo_p + hi_p) / 2 + sub[:, 0] * (hi_p - lo_p) / 2
T = (lo_t + hi_t) / 2 + sub[:, 2] * (hi_t - lo_t) / 2
fig, ax = plt.subplots(figsize=(5.6, 4.2))
tc = ax.tricontourf(P * 1e3, T, D, levels=12, cmap="viridis")
ax.plot(R["best"]["tma_pulse_s"] * 1e3, R["best"]["T_C"], "r*", ms=14, label="optimum")
ax.set(xlabel="TMA pulse (ms)", ylabel="temperature (C)",
       title=f"Desirability (H$_2$O purge {R['best']['purge2_s']:.2f} s) SIMULATED")
fig.colorbar(tc, label="overall desirability"); ax.legend()
fig.tight_layout(); fig.savefig("figures/ch2_rsm_desirability.png", dpi=130); plt.close(fig)
