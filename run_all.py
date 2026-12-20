"""Run all three chapters (about 3 minutes). Results are SIMULATED."""
import runpy
for script in ("ch1_window.py", "ch2_product_wafers.py", "ch3_chamber_life.py"):
    print(f"\n===== {script} =====")
    runpy.run_path(script, run_name="__main__")
