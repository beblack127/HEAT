"""Where does 준혁 ridge v2_final (level, blend_aligned_level) do well? (2026-12-05, diagnostic)
Per dong over the 40 level origins, S4, masked, MAIN fill_lastyear (also no lag): ridge weekly WAPE and 13-week mean error,
and the gap to baseline_v2. Traits from reports/review/hard_dongs.csv (2023 traits, attributes).
Usage: python src/review/ridge_good_dongs.py <codex_root> <ridge_runs_root>
"""
import sys, numpy as np, pandas as pd
from datetime import timedelta
src = open("src/level_gate/run_level_gate.py", encoding="utf-8").read().split("\nout = {")[0]
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2], "reports/review/_tmp"]
g = {"__file__": "src/level_gate/run_level_gate.py", "__name__": "diag"}; exec(src, g)
g["XGRID"] = [None]
tr = pd.read_csv("reports/review/hard_dongs.csv", dtype={"dong": str}).set_index("dong").loc[g["dongs"]]
out = {}
for lag, folder in ((True, "s4_lag_fill_lastyear"), (False, "s4")):
    r, cells = g["run"](g["C"], lag); J = len(g["dongs"])
    aR = np.zeros(J); aB = np.zeros(J); ys = np.zeros(J); e13R = []; e13B = []
    for o, (T, Yt, b, _) in cells.items():
        f = f"{g['RID']}/{folder}/ridge_{g['weeks'][o] + timedelta(days=6)}.csv.gz"
        rr = pd.read_csv(f, dtype={"unit": str}, usecols=["unit", "week_end", g["COL"]]); rr["ds"] = pd.to_datetime(rr.week_end).dt.date - timedelta(days=6)
        R = rr.pivot(index="ds", columns="unit", values=g["COL"]).reindex(index=[g["weeks"][t] for t in T], columns=g["dongs"]).to_numpy(float)
        aR += np.abs(Yt - R).sum(0); aB += np.abs(Yt - b).sum(0); ys += Yt.sum(0)
        e13R.append(np.abs(Yt.sum(0) - R.sum(0)) / Yt.sum(0)); e13B.append(np.abs(Yt.sum(0) - b.sum(0)) / Yt.sum(0))
    out[lag] = pd.DataFrame({"ridge_wape": aR / ys, "v2_wape": aB / ys, "ridge_e13": np.median(e13R, 0), "v2_e13": np.median(e13B, 0)}, index=g["dongs"])
t = tr.join(out[True]).join(out[False].add_suffix("_nolag"))
t["gain"] = t.v2_wape - t.ridge_wape          # > 0: ridge better (lag)
t.to_csv("reports/review/ridge_good_dongs.csv", float_format="%.4f")
J = len(t); k = int(round(0.1 * J))
num = ["size23", "wk_noise23", "spike_rate23", "yoy_repeat", "growth_23_24", "n_steps", "fnb_per_km2", "stations_500m",
       "sk_golmok_share", "sk_baldal_share", "sk_market_share", "sk_tourist_share", "water_share", "border_km", "river_km", "center_km", "wape"]
for title, col, asc in (("A. ridge best 10% (lowest ridge weekly WAPE, lag)", "ridge_wape", True), ("B. ridge beats baseline_v2 most (top 10% gain, lag)", "gain", False)):
    top = t.sort_values(col, ascending=asc).index[:k]; m = t.index.isin(top)
    print(f"\n{title}: n={k}; ridge {t.loc[m,'ridge_wape'].mean()*100:.2f} vs v2 {t.loc[m,'v2_wape'].mean()*100:.2f} | rest ridge {t.loc[~m,'ridge_wape'].mean()*100:.2f} vs v2 {t.loc[~m,'v2_wape'].mean()*100:.2f}")
    for c in num:
        print(f"  {c:17s} top {t.loc[m,c].median():9.3f}  rest {t.loc[~m,c].median():9.3f}  rho {t[c].rank().corr(t[col].rank()*(1 if asc else -1)):+.2f}")
    print("  transfer", int(t.loc[m, "transfer"].sum()), "event_venue", int(t.loc[m, "event_venue"].sum()), "below_floor", int(t.loc[m, "below_floor"].sum()),
          "| group_behavior", t.loc[m, "group_behavior"].value_counts().sort_index().to_dict(), "all", t.group_behavior.value_counts().sort_index().to_dict())
    print(t.loc[top, ["name", "ridge_wape", "v2_wape", "ridge_e13", "v2_e13", "size23", "yoy_repeat", "growth_23_24", "n_steps"]].head(15).to_string(float_format=lambda v: f"{v:.3f}"))
print("\nridge better than baseline_v2 (weekly WAPE, lag):", int((t.gain > 0).sum()), "of", J, "| no lag:", int((t.v2_wape_nolag > t.ridge_wape_nolag).sum()))
print("rank corr of per-dong gain, lag vs no lag:", round(t.gain.rank().corr((t.v2_wape_nolag - t.ridge_wape_nolag).rank()), 3))
