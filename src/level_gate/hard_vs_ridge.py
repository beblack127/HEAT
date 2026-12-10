"""Diagnostic (2026-12-05): baseline_v2, fixed gate x=0.40 and ridge v2_final level on the 42 hard dongs (reports/review/
hard_dongs.csv, defined by baseline_v2 without lag) vs the rest, S4, no lag and fill_lastyear. Not a selection run.
Usage: python src/level_gate/hard_vs_ridge.py <codex_root> <ridge_runs_root>
"""
import sys, numpy as np, pandas as pd
src = open("src/level_gate/run_level_gate.py", encoding="utf-8").read().split("\nout = {")[0]
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2], "reports/level_gate/_tmp"]
g = {"__file__": "src/level_gate/run_level_gate.py", "__name__": "diag"}; exec(src, g)
from datetime import timedelta
hd = pd.read_csv("reports/review/hard_dongs.csv", dtype={"dong": str}); hard = np.isin(g["dongs"], hd.head(42).dong)
g["XGRID"] = [0.40]
for lag, folder in ((False, "s4"), (True, "s4_lag_fill_lastyear")):
    r, cells = g["run"](g["C"], lag)
    A = {k: np.zeros(len(g["dongs"])) for k in ("v2", "gate", "ridge")}; Ys = np.zeros(len(g["dongs"]))
    for o, (T, Yt, b, Fg) in cells.items():
        f = f"{g['RID']}/{folder}/ridge_{g['weeks'][o] + timedelta(days=6)}.csv.gz"
        rr = pd.read_csv(f, dtype={"unit": str}, usecols=["unit", "week_end", g["COL"]]); rr["ds"] = pd.to_datetime(rr.week_end).dt.date - timedelta(days=6)
        R = rr.pivot(index="ds", columns="unit", values=g["COL"]).reindex(index=[g["weeks"][t] for t in T], columns=g["dongs"]).to_numpy(float)
        A["v2"] += np.abs(Yt - b).sum(0); A["gate"] += np.abs(Yt - Fg).sum(0); A["ridge"] += np.abs(Yt - R).sum(0); Ys += Yt.sum(0)
    print("fill_lastyear" if lag else "nolag", " | ".join(f"{k}: all {A[k].sum()/Ys.sum()*100:.2f} hard {A[k][hard].sum()/Ys[hard].sum()*100:.2f} rest {A[k][~hard].sum()/Ys[~hard].sum()*100:.2f}" for k in A))
