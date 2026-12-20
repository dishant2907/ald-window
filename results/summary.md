# ALD-Window results (ALL SIMULATED, not calibrated to any tool)

- 150 C: every 49-site location reaches 98% saturation at a TMA pulse of 180 ms
- 200 C: every 49-site location reaches 98% saturation at a TMA pulse of 160 ms
- 250 C: every 49-site location reaches 98% saturation at a TMA pulse of 160 ms
- GPC with long purges: 1.10 A/cycle at 200 C, 0.91 at 300 C; minimum 0.87 at 340 C, then rises to 1.01 at 380 C as TMA decomposition adds CVD-like growth (upper edge of the window)
- With 1 s purges, GPC at 100 C is 1.43 vs 1.33 with 6 s purges (leftover water causes CVD-like growth)
- Pulse needed for 95% bottom coverage rises from 53 ms at AR 10 to 1374 ms at AR 150; log-log slope at high AR = 1.80 (theory approaches 2)
- Fault diagnosis on 50 simulated wafers (4 faults x 10 random severities + 10 healthy): 62% correct using wafer metrology only, 94% when tool sensor (FDC) readbacks are added. Under-dose and slow-valve faults leave the same wafer fingerprint; only tool sensors tell them apart.
- DOE (gpc): largest effects tma_pulse_s +0.247, T_C -0.211, purge2_s -0.075; curvature +0.056
- DOE (nu): largest effects tma_pulse_s -30.486, purge2_s -3.556, purge1_s -2.973; curvature -18.976
- Conservative starting recipe (200 C, 300 ms TMA, 3 s purges): cycle 6.43 s, 5.3 wafers/h for 10 nm
- Optimised recipe (250 C, 160 ms TMA, purges 1.0/1.2 s): cycle 2.49 s, 10.7 wafers/h, NU 0.97%, min saturation 0.990, step coverage 1.000 at AR 20:1, GPC 1.01 A/cycle
