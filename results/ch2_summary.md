# Chapter 2 results (ALL SIMULATED, not calibrated to any tool)

## 2a. Product-wafer loading
Recipe qualified on blanket wafers: 200 C, 200 ms TMA, 1.2/1.2 s purges.

| Area enhancement (product vs blanket) | Blanket recipe on this wafer: min saturation / NU | Fix 1: longer pulse (ms) / wafers per h | Fix 2: 2x precursor delivery, pulse (ms) / wafers per h |
|---|---|---|---|
| 1x | 1.00 / 0.9% | 160 / 10.8 | 79 / 11.0 |
| 5x | 0.00 / 117.4% | 554 / 9.8 | 277 / 10.5 |
| 20x | 0.00 / 278.2% | 2039 / 7.2 | 1019 / 8.8 |
| 50x | 0.00 / 355.0% | 5031 / 4.7 | 2516 / 6.6 |

Takeaway: a recipe that passes on blanket monitor wafers can badly under-dose a patterned product wafer. Raising precursor delivery recovers more throughput than simply lengthening the pulse.

## 2b. Response-surface optimisation (face-centred CCD, 17 runs, 3 factors)
Model fit R^2: log_nu 0.989, wph 1.000, theta_min 0.991
Best compromise (desirability 0.91): TMA pulse 230 ms, H2O purge 1.30 s, 218 C.
Predicted: NU 0.51%, 10.04 wafers/h, min saturation 1.000.
Confirmation run (full simulator): NU 0.56%, 10.03 wafers/h, min saturation 1.000.
