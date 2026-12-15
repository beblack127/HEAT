"""Blend weight and level window for ridge v2_final (준혁, 2026-12-06).

python -m heat_ml.common.blend_tune --out reports/blend_tune

ridge v2_final = (ridge standalone + seasonal_aligned_level) / 2, where
  seasonal_aligned_level = holiday-aligned same week last year x exp(r13),
  r13 = log(mean of the last 13 weeks / mean of the same 13 weeks a year earlier) on the S4 input.
This script varies only the blend step; the saved ridge forecasts (runs/s4) are reused, no refit.
  w  ridge weight in {0, 0.1, ..., 1}             (current 0.5)
  k  level window in {1, 4, 8, 13} weeks           (current 13): r_k uses the last k weeks vs the same k weeks
     52 weeks earlier (week - 52, as heat_ml.level.level_ratio).
Scoring (same as heat_ml.common.score_rule, S4 only, transfer dongs excluded):
  emerging  34 masked origins, P@10 and spearman on 318 size-floor dongs (heat_dl.s4.Masked)
  level     40 pool origins, WAPE on 424 dongs, anomaly weeks not scored; baseline_v2 shown for reference
The grid is diagnostic only (selection rule: never choose settings on the scored origins). The honest number is the
walk-forward choice: at each origin pick (w, k) on earlier origins whose 13 weeks ended (at least MIN_PRIOR), then
score it at that origin; compared with the current (0.5, 13) on the same origins.
"""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from heat_dl.s4 import Masked, S4Panel, spearman, topk
from heat_ml.common.score_rule import COND, H, baseline_v2, blocks, load_runs, mat, mbb
from heat_ml.level import level_ratio
from heat_ml.data import WEEK

ROOT = Path(__file__).resolve().parents[2]
WS = [round(x, 1) for x in np.arange(0, 1.01, 0.1)]
KS = [1, 4, 8, 13]
CURRENT = (0.5, 13)
MIN_PRIOR = 10


def ratio(history, origin, k):
    recent = history.loc[origin - (k - 1) * WEEK:origin]
    earlier = history.loc[origin - (51 + k) * WEEK:origin - 52 * WEEK]
    if len(recent) < k or len(earlier) < k:
        return pd.Series(np.nan, index=history.columns)
    full = recent.notna().sum().eq(k) & earlier.notna().sum().eq(k)
    return np.log(recent.mean() / earlier.mean()).where(full)


def forecasts(panel, runs, units):
    """origin -> (standalone, {k: reference_k}) as (13 x units) arrays."""
    out, gap = {}, 0.0
    for origin, frame in runs.items():
        S = mat(frame, f"{COND}|standalone", units)
        SAL = mat(frame, "seasonal_aligned_level", units)
        hist = panel.corrected(origin)
        r13 = level_ratio(hist, origin).reindex(units).to_numpy()
        aligned = SAL / np.exp(r13)[None, :]
        refs = {}
        for k in KS:
            rk = ratio(hist, origin, k).reindex(units).to_numpy()
            refs[k] = aligned * np.exp(rk)[None, :]
        both = np.isfinite(refs[13]) & np.isfinite(SAL)
        gap = max(gap, float(np.nanmax(np.abs(refs[13][both] - SAL[both]) / np.maximum(SAL[both], 1))))
        out[origin] = (S, refs)
    return out, gap


def blend(S, R, w):
    P = w * S + (1 - w) * R
    return np.where(np.isfinite(P), P, S)          # no reference (short history): ridge alone


def score(M, F, units):
    jcols = [units.index(d) for d in M.dongs]
    em, lv = [], []
    for o in M.origins(H):
        origin = M.weeks[o]
        g, _ = M.truth(o, H)
        km = ~np.isin(M.kdongs, list(M.transfer_affected(o, H)))
        S, refs = F[origin]
        tt = topk(g[km])
        for w, k in product(WS, KS):
            p = M.predicted_change(o, H, blend(S, refs[k], w)[:, jcols])[km]
            em.append({"origin": origin, "w": w, "k": k, "P@10": len(topk(p) & tt) / len(tt),
                       "spearman": spearman(p, g[km])})
    v2 = baseline_v2(M)
    all_o = {M.weeks.get_loc(t): t for t in F}
    for o, origin in sorted(all_o.items()):
        t = np.arange(o + 1, o + H + 1)
        if t[-1] > M.i_end:
            continue
        Y, wk = M.W[t], ~M.mask[t]
        notr = ~np.isin(M.dongs, list(M.transfer_affected(o, H)))
        Fv = v2.get(o)
        sel = wk[:, None] & notr[None, :]
        if Fv is not None:
            sel &= np.isfinite(Fv)
            lv.append({"origin": origin, "w": "v2", "k": "v2", "pool": True,
                       "abs_err": float(np.abs(Y - Fv)[sel].sum()), "actual": float(Y[sel].sum())})
        S, refs = F[origin]
        for w, k in product(WS, KS):
            P = blend(S, refs[k], w)[:, jcols]
            lv.append({"origin": origin, "w": w, "k": k, "pool": Fv is not None,
                       "abs_err": float(np.abs(Y - P)[sel].sum()), "actual": float(Y[sel].sum())})
    lv = pd.DataFrame(lv)
    lv["wape"] = 100 * lv.abs_err / lv.actual
    return pd.DataFrame(em), lv


def walk_forward(table, metric, better):
    """At each origin choose (w, k) on earlier origins whose 13 weeks ended; return per-origin chosen and current."""
    origins = sorted(table.origin.unique())
    rows = []
    for o in origins:
        prior = table.loc[table.origin + pd.Timedelta(weeks=H) <= o]
        if prior.origin.nunique() < MIN_PRIOR:
            continue
        if metric == "wape":
            agg = prior.groupby(["w", "k"]).apply(lambda x: x.abs_err.sum() / x.actual.sum(), include_groups=False)
            w, k = agg.idxmin()
        else:
            agg = prior.groupby(["w", "k"])[["P@10", "spearman"]].mean().sort_values(["P@10", "spearman"])
            w, k = agg.index[-1]
        now = table.loc[table.origin.eq(o)].set_index(["w", "k"])
        rows.append({"origin": o, "w": w, "k": k, "chosen": now.loc[(w, k), metric],
                     "current": now.loc[CURRENT, metric]})
    return pd.DataFrame(rows)


def compare(wf, lower_better):
    d = (wf.current - wf.chosen if lower_better else wf.chosen - wf.current).to_numpy()   # > 0: chosen better
    lo, hi, share = mbb(d)
    return {"origins": len(wf), "chosen_mean": round(float(wf.chosen.mean()), 4),
            "current_mean": round(float(wf.current.mean()), 4),
            "better_equal_worse": [int((d > 1e-9).sum()), int((abs(d) <= 1e-9).sum()), int((d < -1e-9).sum())],
            "blocks_better_equal_worse": blocks(list(wf.origin), d),
            "bootstrap_95": [round(lo, 4), round(hi, 4)], "bootstrap_share_better": round(share, 3),
            "choices": wf.groupby(["w", "k"]).size().rename("n").reset_index().to_dict("records")}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, default=ROOT / "heat_ml/common/runs/s4")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    panel = S4Panel()
    M = Masked(panel)
    units = list(panel.units)
    F, gap = forecasts(panel, load_runs(args.runs), units)
    em, lv = score(M, F, units)
    em.to_csv(args.out / "emerging_grid_by_origin.csv", index=False, encoding="utf-8-sig")
    lv.to_csv(args.out / "level_grid_by_origin.csv", index=False, encoding="utf-8-sig")
    grid_em = em.groupby(["w", "k"])[["P@10", "spearman"]].mean().round(4)
    pool = lv.loc[lv.pool]
    grid_lv = pool.groupby(["w", "k"]).apply(lambda x: 100 * x.abs_err.sum() / x.actual.sum(),
                                             include_groups=False).round(3).rename("pooled_wape")
    grid_em.to_csv(args.out / "emerging_grid.csv", encoding="utf-8-sig")
    grid_lv.to_csv(args.out / "level_grid.csv", encoding="utf-8-sig")
    wf_em = walk_forward(em, "P@10", "max")
    wf_lv = walk_forward(lv.loc[lv.w.ne("v2")].astype({"w": float, "k": int}), "wape", "min")
    wf_lv = wf_lv.loc[wf_lv.origin.isin(pool.origin.unique())]
    wf_em.to_csv(args.out / "emerging_walk_forward.csv", index=False, encoding="utf-8-sig")
    wf_lv.to_csv(args.out / "level_walk_forward.csv", index=False, encoding="utf-8-sig")
    summary = {"check_reference_k13_max_rel_gap": gap,
               "emerging_walk_forward": compare(wf_em, False),
               "level_walk_forward": compare(wf_lv, True),
               "level_baseline_v2_pooled_wape": round(float(100 * pool.loc[pool.w.eq("v2")].abs_err.sum()
                                                            / pool.loc[pool.w.eq("v2")].actual.sum()), 3)}
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str),
                                           encoding="utf-8")
    print(grid_em["P@10"].unstack("k").to_string())
    print(grid_em["spearman"].unstack("k").to_string())
    print(grid_lv.unstack("k").to_string())
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
