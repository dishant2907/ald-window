# Chapter 3 results (ALL SIMULATED, not calibrated to any tool)

6000 production wafers; ampoule life 2400 wafers; valve wear 0.016 ms per wafer; heater creep 0.008 C per wafer between wet cleans (every 2500 wafers). Metrology on 1 wafer in 10.
Limits found from the simulator: delivery must stay above 79% of nominal and valve delay below 44 ms to keep NU under 1.2%.

| Strategy | Wafers out of spec | Unplanned stops | Planned part changes | Ampoule fill left at change |
|---|---|---|---|---|
| Reactive (fix after failure) | 5 | 6 | 0 | 19% |
| Run-to-run control only | 13 | 3 | 0 | 20% |
| R2R + predictive (FDC trends) | 0 | 0 | 5 | 20% |

Takeaways: run-to-run control removes nuisance stops from slow drift but also hides the early signs of under-dosing, so failures arrive later and more wafers are hit. Trending tool sensors (TMA pressure spike, valve open time) forecasts the failure and turns it into a planned part change, with nearly the same precursor use.
