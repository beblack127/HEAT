"""Sensitivity: rescore ridge v2_final with the unclear (clear=0) transfer dongs excluded too (준혁, 2026-12-06).

python -m heat_ml.common.score_unclear --out reports/unclear_transfers

data/processed/transfers/transfers.csv has 7 events; the rule excludes only the clear=1 ones (4 dongs, per origin,
transfer week within o-64 .. o+13). The 4 clear=0 events touch 7 dongs (창2·쌍문1·월계2, 제기·길음2·종암·월곡1).
Variants (S4 input, raw truth, same scoring as heat_ml.common.score_rule):
  rule      clear=1 per origin (as now)
  window    clear=0 and clear=1 alike, per origin
  always    clear=1 per origin + the 7 clear=0 dongs at every origin
Emerging: 34 masked origins, P@10 / spearman, ridge v2_final, ridge standalone, blend (재민 baseline).
Level: 40 pool origins, WAPE on 424 dongs, baseline_v2, ridge v2_final, ridge standalone, ridge+v2.
Sensitivity only: the dong list is not changed for model selection.
"""

import argparse
import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from heat_dl.s4 import LAG, TRANSFERS, Masked, S4Panel, spearman, topk
from heat_ml.common.score_rule import COND, H, baseline_v2, blocks, load_runs, mat, mbb

ROOT = Path(__file__).resolve().parents[2]


def excluders(M):
    t = pd.read_csv(TRANSFERS, dtype={"dong_up": str, "dong_down": str})
    every = [(pd.Timestamp(w) + timedelta(days=6), u, d) for w, u, d in zip(t.week, t.dong_up, t.dong_down)]
    unclear = set(t.loc[t.clear.eq(0), ["dong_up", "dong_down"]].to_numpy().ravel())

    def window(o, events):
        lo, hi = M.weeks[max(0, o - LAG - 12)], M.weeks[min(M.n - 1, o + H)]
        return {c for w, up, dn in events if lo <= w <= hi for c in (up, dn)}

    rule = lambda o: M.transfer_affected(o, H)
    return {"rule": rule, "window": lambda o: window(o, every), "always": lambda o: rule(o) | unclear}, unclear


def compare(p, cand, ref, lower_better):
    d = (p[ref] - p[cand] if lower_better else p[cand] - p[ref]).to_numpy()     # > 0: cand better
    lo, hi, share = mbb(d)
    return {"diff": round(float(d.mean()), 4), "better_equal_worse": [int((d > 1e-9).sum()), int((abs(d) <= 1e-9).sum()),
            int((d < -1e-9).sum())], "blocks": blocks(list(p.index), d), "bootstrap_95": [round(lo, 4), round(hi, 4)],
            "bootstrap_share_better": round(share, 3)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, default=ROOT / "heat_ml/common/runs/s4")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    panel = S4Panel()
    M = Masked(panel)
    units = list(panel.units)
    jcols = [units.index(d) for d in M.dongs]
    runs = load_runs(args.runs)
    ex, unclear = excluders(M)

    em = []
    for o in M.origins(H):
        origin = M.weeks[o]
        g, _ = M.truth(o, H)
        f = runs[origin]
        preds = {"ridge v2_final": M.predicted_change(o, H, mat(f, f"{COND}|blend_aligned_level", units)[:, jcols]),
                 "ridge standalone": M.predicted_change(o, H, mat(f, f"{COND}|standalone", units)[:, jcols]),
                 "blend": M.baselines(o, H)["blend(4주 변화+0.25×기저 단계)"]}
        for var, fn in ex.items():
            km = ~np.isin(M.kdongs, list(fn(o)))
            tt = topk(g[km])
            for name, p in preds.items():
                em.append({"variant": var, "origin": origin, "candidate": name, "n_dongs": int(km.sum()),
                           "P@10": len(topk(p[km]) & tt) / len(tt), "spearman": spearman(p[km], g[km])})
    em = pd.DataFrame(em)

    v2 = baseline_v2(M)
    lv = []
    for o, F in v2.items():
        origin = M.weeks[o]
        t = np.arange(o + 1, o + H + 1)
        Y, wk = M.W[t], ~M.mask[t]
        f = runs[origin]
        rst = mat(f, f"{COND}|standalone", units)[:, jcols]
        cands = {"baseline_v2": F, "ridge v2_final": mat(f, f"{COND}|blend_aligned_level", units)[:, jcols],
                 "ridge standalone": rst, "ridge+v2": (rst + F) / 2}
        for var, fn in ex.items():
            keep = ~np.isin(M.dongs, list(fn(o)))
            sel = wk[:, None] & keep[None, :] & np.isfinite(F)
            for name, P in cands.items():
                lv.append({"variant": var, "origin": origin, "candidate": name, "n_dongs": int(keep.sum()),
                           "abs_err": float(np.abs(Y - P)[sel].sum()), "actual": float(Y[sel].sum())})
    lv = pd.DataFrame(lv)
    lv["wape"] = 100 * lv.abs_err / lv.actual
    em.to_csv(args.out / "emerging_by_origin.csv", index=False, encoding="utf-8-sig")
    lv.to_csv(args.out / "level_by_origin.csv", index=False, encoding="utf-8-sig")

    summary = {"unclear_dongs": sorted(unclear)}
    for var in ex:
        e = em.loc[em.variant.eq(var)]
        pe = e.pivot(index="origin", columns="candidate", values="P@10")
        ps = e.pivot(index="origin", columns="candidate", values="spearman")
        l = lv.loc[lv.variant.eq(var)]
        pl = l.pivot(index="origin", columns="candidate", values="wape")
        pooled = l.groupby("candidate").apply(lambda x: 100 * x.abs_err.sum() / x.actual.sum(), include_groups=False)
        summary[var] = {
            "emerging_dongs_min_max": [int(e.n_dongs.min()), int(e.n_dongs.max())],
            "P@10": pe.mean().round(4).to_dict(), "spearman": ps.mean().round(4).to_dict(),
            "ridge_vs_blend_P@10": compare(pe, "ridge v2_final", "blend", False),
            "level_dongs_min_max": [int(l.n_dongs.min()), int(l.n_dongs.max())],
            "mean_wape": pl.mean().round(3).to_dict(), "pooled_wape": pooled.round(3).to_dict(),
            **{f"{c}_vs_baseline_v2_wape": compare(pl, c, "baseline_v2", True)
               for c in ("ridge v2_final", "ridge+v2")}}
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str),
                                           encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
