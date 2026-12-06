"""Diagnostic after the level-gate result (not used for the judgement): gate with a FIXED threshold (no walk-forward
choice), S4, no lag and fill_lastyear, to separate 'the gate does not work under lag' from 'the threshold choice fails'.
Usage: python src/level_gate/diag_fixed_x.py <codex_root> <ridge_runs_root>
"""
import sys, types
src = open("src/level_gate/run_level_gate.py", encoding="utf-8").read().split("\nout = {")[0]
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2], "reports/level_gate/_diag"]
g = {"__file__": "src/level_gate/run_level_gate.py", "__name__": "diag"}; exec(src, g)
for lag in (False, True):
    for x in (0.10, 0.20, 0.30, 0.40):
        g["XGRID"] = [x]; r, cells = g["run"](g["C"], lag)
        d = r.wape_v2 - r.wape_gate
        print(f"{'fill_lastyear' if lag else 'nolag':13s} x={x:.2f} v2 {r.wape_v2.mean()*100:.3f} gate {r.wape_gate.mean()*100:.3f} better/worse {(d>0).sum()}/{(d<0).sum()} switched {r.switched.mean():.3f}")
