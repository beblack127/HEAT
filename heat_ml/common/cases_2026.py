"""2026 final test: per-dong results for case studies (after the one scored run, nothing is re-judged).

  HEAT_DATA_END=2026-10-25 HEAT_S4_TARGET=<2026 table> python -m heat_ml.common.cases_2026

Uses final_test.py's own candidates and dong sets. Writes (local, contains no raw mobility values beyond ratios):
  heat_ml/final/test2026/cases/level_dong_origin.csv     origin, unit, e13 per model (signed and absolute)
  heat_ml/final/test2026/cases/emerging_dong_origin.csv  origin, unit, true / predicted change score, top-10% flags
"""
import numpy as np
import pandas as pd

from .final_test import (H, Ctx, add_routed, level_candidates, load_runs, out_dir, ridge_candidates, run_dir,
                         check_data_end)
from heat_dl.s4 import topk

MODELS_L = ["v2_ly+gate", "baseline_v2", "last year same week", "ridge v2_final", "exp4 routed (level)"]
MODELS_E = ["ridge v2_final", "ref_adjust", "exp4 routed (emerging)"]


def main():
    check_data_end("test2026")
    out = out_dir("test2026") / "cases"
    out.mkdir(parents=True, exist_ok=True)
    c = Ctx()
    runs = load_runs(out_dir("test2026") / "runs")
    other = {m: load_runs(run_dir("test2026", m)) for m in ("lightgbm", "fourier")}
    R = ridge_candidates(c, runs)
    LV = level_candidates(c)
    add_routed(c, R, LV, runs, other)
    M = c.M
    lrows, erows = [], []
    for origin in sorted(runs):
        o = int(c.weeks.get_loc(origin))
        keep = ~np.isin(c.dongs, list(c.excluded(o)))
        t = np.arange(o + 1, o + H + 1)
        Y = M.W[t]
        cs = {**LV[o]["forecasts"], **R[origin]}
        ysum = Y.sum(0)
        rec = {"origin": origin, "unit": c.dongs, "keep": keep, "y13": ysum / H,
               "y13_ly": M.C[[c.ref(x) for x in t]].sum(0) / H,
               "m13_known": LV[o]["forecasts"]["baseline_v2"].shape and np.nan,
               "past_wape": LV[o]["past_wape"]}
        for m in MODELS_L:
            P = cs[m]
            rec[f"err13|{m}"] = (P.sum(0) - ysum) / ysum            # signed: + = over-forecast
        lrows.append(pd.DataFrame(rec))
        g, _ = M.truth(o, H)
        if g is None:
            continue
        km = ~np.isin(M.kdongs, list(c.excluded(o)))
        kd = M.kdongs[km]
        tt = topk(g[km], 0.10)
        e = {"origin": origin, "unit": kd, "true": g[km], "true_top10": np.isin(np.arange(km.sum()), list(tt))}
        for m in MODELS_E:
            p = M.predicted_change(o, H, cs[m])[km]
            e[f"pred|{m}"] = p
            e[f"top10|{m}"] = np.isin(np.arange(km.sum()), list(topk(p, 0.10)))
        erows.append(pd.DataFrame(e))
    L = pd.concat(lrows, ignore_index=True).drop(columns="m13_known")
    E = pd.concat(erows, ignore_index=True)
    L.to_csv(out / "level_dong_origin.csv", index=False, float_format="%.6f")
    E.to_csv(out / "emerging_dong_origin.csv", index=False, float_format="%.6f")
    print(len(L), len(E), L.origin.nunique(), E.origin.nunique())


if __name__ == "__main__":
    main()
