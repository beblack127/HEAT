"""Score the step-change variants (experiments/shift_plan_2026-12-06.md) against ridge v2_final, S4 input.

python -m heat_ml.common.score_shift --out reports/shift

Candidates: current (runs/s4 blend_aligned_level), ref_adjust (current standalone + step-adjusted reference from
runs/shift_adjust, / 2), adjust and p7 (blend_aligned_level of their runs); standalones of adjust and p7 too.
Emerging: 34 masked origins, P@10 / spearman (clear=1 transfer dongs excluded), plus mean |predicted - true change| on
the size-floor dongs with a change point at the origin. Level: 40 pool origins, WAPE on 424 dongs (clear=1 transfer
dongs excluded), plus WAPE on the dongs with a change point at the origin.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from heat_dl.s4 import Masked, S4Panel, spearman, topk
from heat_ml.common.score_rule import COND, H, baseline_v2, blocks, load_runs, mat, mbb
from heat_ml.level import detect_shifts

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "heat_ml/common/runs"
BL = f"{COND}|blend_aligned_level"
ST = f"{COND}|standalone"


def candidates(units):
    cur, adj, p7 = (load_runs(RUNS / d) for d in ("s4", "shift_adjust", "shift_p7"))
    out = {}
    for o in cur:
        if o not in adj or o not in p7:
            raise ValueError(f"missing run at {o.date()}")
        s = mat(cur[o], ST, units)
        ref = mat(adj[o], "seasonal_aligned_level", units)
        ra = (s + ref) / 2
        out[o] = {"current": mat(cur[o], BL, units), "ref_adjust": np.where(np.isfinite(ra), ra, s),
                  "adjust": mat(adj[o], BL, units), "p7": mat(p7[o], BL, units),
                  "current standalone": s, "adjust standalone": mat(adj[o], ST, units),
                  "p7 standalone": mat(p7[o], ST, units)}
        for k, v in out[o].items():                       # no reference (short history): ridge alone, as in runs
            if not np.isfinite(v).all():
                out[o][k] = np.where(np.isfinite(v), v, s)
    return out


def compare(p, cand, ref, lower_better):
    d = (p[ref] - p[cand] if lower_better else p[cand] - p[ref]).to_numpy()
    lo, hi, share = mbb(d)
    return {"diff": round(float(d.mean()), 4), "better_equal_worse": [int((d > 1e-9).sum()), int((abs(d) <= 1e-9).sum()),
            int((d < -1e-9).sum())], "blocks": blocks(list(p.index), d), "bootstrap_95": [round(lo, 4), round(hi, 4)],
            "bootstrap_share_better": round(share, 3)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    panel = S4Panel()
    M = Masked(panel)
    units = list(panel.units)
    jcols = [units.index(d) for d in M.dongs]
    C = candidates(units)
    shifted = {o: set(detect_shifts(panel.corrected(o), o).dropna(subset=["shift_week"]).index) for o in C}

    em = []
    for o in M.origins(H):
        origin = M.weeks[o]
        g, _ = M.truth(o, H)
        km = ~np.isin(M.kdongs, list(M.transfer_affected(o, H)))
        sh = km & np.isin(M.kdongs, list(shifted[origin]))
        tt = topk(g[km])
        preds = {k: M.predicted_change(o, H, v[:, jcols]) for k, v in C[origin].items()}
        preds["blend"] = M.baselines(o, H)["blend(4주 변화+0.25×기저 단계)"]
        for k, p in preds.items():
            em.append({"origin": origin, "candidate": k, "P@10": len(topk(p[km]) & tt) / len(tt),
                       "spearman": spearman(p[km], g[km]), "n_shift": int(sh.sum()),
                       "shift_abs_err": float(np.abs(p[sh] - g[sh]).sum())})
    em = pd.DataFrame(em)

    v2 = baseline_v2(M)
    lv = []
    for o, F in v2.items():
        origin = M.weeks[o]
        t = np.arange(o + 1, o + H + 1)
        Y, wk = M.W[t], ~M.mask[t]
        keep = ~np.isin(M.dongs, list(M.transfer_affected(o, H)))
        sh = keep & np.isin(M.dongs, list(shifted[origin]))
        cands = {k: v[:, jcols] for k, v in C[origin].items()} | {"baseline_v2": F}
        for part, dm in (("all", keep), ("shifted", sh)):
            sel = wk[:, None] & dm[None, :] & np.isfinite(F)
            for k, P in cands.items():
                lv.append({"part": part, "origin": origin, "candidate": k, "n_dongs": int(dm.sum()),
                           "abs_err": float(np.abs(Y - P)[sel].sum()), "actual": float(Y[sel].sum())})
    lv = pd.DataFrame(lv)
    lv["wape"] = 100 * lv.abs_err / lv.actual
    em.to_csv(args.out / "emerging_by_origin.csv", index=False, encoding="utf-8-sig")
    lv.to_csv(args.out / "level_by_origin.csv", index=False, encoding="utf-8-sig")

    pe = em.pivot(index="origin", columns="candidate", values="P@10")
    ps = em.pivot(index="origin", columns="candidate", values="spearman")
    shift_err = em.groupby("candidate").apply(lambda x: x.shift_abs_err.sum() / x.n_shift.sum(), include_groups=False)
    la = lv.loc[lv.part.eq("all")]
    pl = la.pivot(index="origin", columns="candidate", values="wape")
    pooled = lambda x: 100 * x.abs_err.sum() / x.actual.sum()
    summary = {
        "shifted_dongs_per_origin": [min(len(v) for v in shifted.values()), max(len(v) for v in shifted.values())],
        "emerging_P@10": pe.mean().round(4).to_dict(), "emerging_spearman": ps.mean().round(4).to_dict(),
        "emerging_shifted_mean_abs_err": shift_err.round(4).to_dict(),
        "emerging_shifted_n_per_origin": [int(em.n_shift.min()), int(em.n_shift.max())],
        "level_pooled_wape": la.groupby("candidate").apply(pooled, include_groups=False).round(3).to_dict(),
        "level_shifted_pooled_wape": lv.loc[lv.part.eq("shifted")].groupby("candidate").apply(
            pooled, include_groups=False).round(3).to_dict(),
        "vs_current": {k: {"emerging_P@10": compare(pe, k, "current", False),
                           "emerging_spearman": compare(ps, k, "current", False),
                           "level_wape": compare(pl, k, "current", True)}
                       for k in ("ref_adjust", "adjust", "p7")}}
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str),
                                           encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
