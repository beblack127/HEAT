"""Score the champion under the release lag (config/release_lag_plan.yaml), against baselines under the same lag.

python -m heat_ml.common.score_lag --out reports/release_lag

Emerging (34 masked origins, 318 size-floor dongs minus transfer dongs, 재민 truth unchanged):
  ridge   forecasts from heat_ml/common/runs/s4_lag_<mode> -> predicted share change on the masked weeks
  blend   change_4w + 0.25 x base step from the mode's history (fill: gap weeks filled; shift: from a(o))
Level (40 origins 2024-09-01..2025-06-01, 424 dongs minus transfer dongs, masked weeks, raw truth):
  ridge   same forecasts, blend_aligned_level
  baseline_v2  recent 13-week mean from the mode's history + w_j (holiday-aligned same week last year - mean);
               w_j pooled (lam=4) on earlier origins whose 13 target weeks ended by a(o), each with its own lagged mean
No-lag numbers (heat_ml/common/runs/s4, the earlier tables) are shown next to them.
Judgement on the MAIN mode (fill_lastyear) with selection_rule conditions 1-4 (emerging) and the level conditions.
"""

import argparse
import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from heat_dl.s4 import LAG, Masked, S4Panel, spearman, topk
from src.gt_refine.panel import holiday_ref_week

from .release_lag import MODES, gap_fill, last_known_week, load_subway
from .score_rule import COND, blocks, load_runs, mat, mbb

ROOT = Path(__file__).resolve().parents[2]
H, LAM = 13, 4
MAIN = "fill_lastyear"


class LagHistory:
    """S4 weekly history (재민 424 dongs) as known at origin o under a mode."""

    def __init__(self, M):
        self.M = M
        self.C = pd.DataFrame(M.C, index=M.weeks, columns=M.dongs)
        self.s7, self.smt = load_subway(M.weeks, M.dongs)
        self.cache = {}

    def at(self, o, mode):
        """(matrix n x dongs with rows after the info end unusable, index of the info end)."""
        key = (o, mode)
        if key in self.cache:
            return self.cache[key]
        M = self.M
        if mode == "none":
            out = (M.C, o)
        else:
            a = last_known_week(M.weeks[o])
            ia = int(M.weeks.get_loc(a))
            X = M.C.copy()
            X[ia + 1:] = np.nan
            if mode == "shift":
                out = (X, ia)
            else:
                known = self.C.loc[:a]
                for w, v in gap_fill(known, a, M.weeks[o], mode, self.s7, self.smt).items():
                    X[int(M.weeks.get_loc(w))] = v.reindex(M.dongs).to_numpy()
                out = (X, o)
        self.cache[key] = out
        return out


def lsh(X, rows):
    s = np.nansum(X[rows], 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.log(s / s.sum())
    return r


def blend_at(M, X, e, o):
    r = lambda x, y: list(range(x, y + 1))
    lB = lsh(X, r(o + 1 - LAG, o + H - LAG))
    ly4 = lsh(X, r(e - 3 - LAG, e - LAG))
    return (lsh(X, r(e - 3, e)) - ly4 + 0.25 * (ly4 - lB))[M.keep]


def emerging(M, LH, units, jcols):
    rows = []
    for mode in ("none", *MODES):
        ml = load_runs(ROOT / ("heat_ml/common/runs/s4" if mode == "none" else f"heat_ml/common/runs/s4_lag_{mode}"))
        for o in M.origins(H):
            origin = M.weeks[o]
            g, _ = M.truth(o, H)
            X, e = LH.at(o, mode)
            preds = {"blend": blend_at(M, X, e, o)}
            if origin in ml:
                preds["ridge v2_final"] = M.predicted_change(o, H, mat(ml[origin], f"{COND}|blend_aligned_level", units)[:, jcols])
            km = ~np.isin(M.kdongs, list(M.transfer_affected(o, H)))
            gg, tt = g[km], topk(g[km])
            for name, p in preds.items():
                rows.append({"mode": mode, "origin": origin, "candidate": name, "gap_weeks": o - e if mode == "shift" else
                             int((origin - last_known_week(origin)) / timedelta(weeks=1)),
                             "P@10": len(topk(p[km]) & tt) / len(tt), "spearman": spearman(p[km], gg)})
    return pd.DataFrame(rows)


def baseline_v2_lag(M, LH, mode):
    weeks, W = M.weeks, M.W
    n = len(weeks)
    widx = {w: i for i, w in enumerate(weeks)}
    ref = lambda t: widx[pd.Timestamp(holiday_ref_week((weeks[t] - timedelta(days=6)).date())) + timedelta(days=6)]
    m23 = W[[i for i, w in enumerate(weeks) if w.year == 2023]].mean(0)
    L = {}
    for o in range(LAG + 12, n - H):
        T = [t for t in range(o + 1, o + H + 1) if not M.mask[t]]
        if not T:
            continue
        X, e = LH.at(o, mode)
        L[o] = (np.nanmean(X[e - 12:e + 1], axis=0), M.C[[ref(t) for t in T]], W[T], T)
    ev = [o for o in L if sum(p + H <= o for p in L) >= 10]          # the same 40 origins as without lag
    out, used = {}, {}
    for o in ev:
        a = int(weeks.get_loc(last_known_week(weeks[o]))) if mode != "none" else o
        tr = [p for p in L if p + H <= a]
        D = np.vstack([(L[p][1] - L[p][0]) / m23 for p in tr])
        E = np.vstack([(L[p][2] - L[p][0]) / m23 for p in tr])
        num, S = (D * E).sum(0), (D ** 2).sum(0)
        cg = num.sum() / S.sum()
        w = cg + S / (S + LAM * np.median(S)) * (num / S - cg)
        Mo = L[o][0]
        F = np.full((H, len(Mo)), np.nan)
        for t in L[o][3]:
            F[t - o - 1] = Mo + w * (M.C[ref(t)] - Mo)
        out[o], used[o] = F, len(tr)
    return out, used


def level(M, LH, units, jcols):
    rows, fit_counts = [], {}
    for mode in ("none", *MODES):
        ml = load_runs(ROOT / ("heat_ml/common/runs/s4" if mode == "none" else f"heat_ml/common/runs/s4_lag_{mode}"))
        v2, used = baseline_v2_lag(M, LH, mode)
        fit_counts[mode] = [min(used.values()), max(used.values())]
        for o, F in v2.items():
            origin = M.weeks[o]
            t = np.arange(o + 1, o + H + 1)
            Y = M.W[t]
            notr = ~np.isin(M.dongs, list(M.transfer_affected(o, H)))
            sel = (~M.mask[t])[:, None] & notr[None, :] & np.isfinite(F)
            cands = {"baseline_v2": F}
            if origin in ml:
                cands["ridge v2_final"] = mat(ml[origin], f"{COND}|blend_aligned_level", units)[:, jcols]
            for name, P in cands.items():
                rows.append({"mode": mode, "origin": origin, "candidate": name,
                             "wape": 100 * float(np.abs(Y - P)[sel].sum() / Y[sel].sum())})
    return pd.DataFrame(rows), fit_counts


def judge_emerging(em, mode):
    p = em.loc[em["mode"].eq(mode)].pivot_table(index="origin", columns="candidate", values=["P@10", "spearman"]).dropna()
    d = (p["P@10"]["ridge v2_final"] - p["P@10"]["blend"]).to_numpy()
    lo, hi, share = mbb(d)
    bl = blocks(list(p.index), d)
    sd = float((p["spearman"]["ridge v2_final"] - p["spearman"]["blend"]).mean())
    return {"origins": len(d),
            "P@10": [round(float(p["P@10"]["ridge v2_final"].mean()), 4), round(float(p["P@10"]["blend"].mean()), 4)],
            "spearman": [round(float(p["spearman"]["ridge v2_final"].mean()), 4), round(float(p["spearman"]["blend"].mean()), 4)],
            "origins_better_equal_worse": [int((d > 1e-9).sum()), int((abs(d) <= 1e-9).sum()), int((d < -1e-9).sum())],
            "blocks_better_equal_worse": bl, "bootstrap_95": [round(lo, 4), round(hi, 4)], "bootstrap_share_above_0": round(share, 3),
            "checks": {"1_mean_P@10_higher": bool(d.mean() > 0), "2_bootstrap>=0.90": bool(share >= 0.90),
                       "3_blocks_won>=lost": bool(bl[0] >= bl[2]), "4_spearman_not_lower_by_0.01": bool(sd >= -0.01)},
            "condition_5": "not re-run under lag (plan)"}


def judge_level(lv, mode):
    p = lv.loc[lv["mode"].eq(mode)].pivot_table(index="origin", columns="candidate", values="wape").dropna()
    d = (p["baseline_v2"] - p["ridge v2_final"]).to_numpy()
    lo, hi, share = mbb(d)
    bl = blocks(list(p.index), d)
    return {"origins": len(d), "mean_wape": {c: round(float(p[c].mean()), 3) for c in p},
            "origins_better_equal_worse": [int((d > 1e-9).sum()), int((abs(d) <= 1e-9).sum()), int((d < -1e-9).sum())],
            "blocks_better_equal_worse": bl, "bootstrap_95": [round(lo, 3), round(hi, 3)], "bootstrap_share_above_0": round(share, 3),
            "ridge_replaces_baseline_v2": bool(d.mean() > 0 and share >= 0.90 and bl[0] >= bl[2])}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "reports/release_lag")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    s4 = S4Panel()
    M = Masked(s4)
    units = list(s4.units)
    jcols = [units.index(d) for d in M.dongs]
    LH = LagHistory(M)
    # sanity: blend without lag equals heat_dl.s4.Masked.baselines
    o = M.origins(H)[0]
    gap = np.nanmax(np.abs(blend_at(M, M.C, o, o) - M.baselines(o, H)["blend(4주 변화+0.25×기저 단계)"]))
    em = emerging(M, LH, units, jcols)
    lv, fit_counts = level(M, LH, units, jcols)
    em.to_csv(args.out / "emerging_by_origin.csv", index=False, encoding="utf-8-sig")
    lv.to_csv(args.out / "level_by_origin.csv", index=False, encoding="utf-8-sig")
    table_e = em.groupby(["mode", "candidate"])[["P@10", "spearman"]].mean().round(4)
    table_l = lv.groupby(["mode", "candidate"]).wape.mean().round(3)
    summary = {"sanity_blend_nolag_max_gap": float(gap),
               "mean_gap_weeks_34_origins": round(float(em.loc[em["mode"].eq(MAIN) & em.candidate.eq("blend"), "gap_weeks"].mean()), 2),
               "baseline_v2_fit_origins_min_max": fit_counts,
               "emerging_mean": {f"{m}|{c}": v for (m, c), v in table_e.to_dict(orient="index").items()},
               "level_mean_wape": {f"{m}|{c}": v for (m, c), v in table_l.to_dict().items()},
               "judgement": {mode: {"emerging_ridge_vs_blend": judge_emerging(em, mode),
                                    "level_ridge_vs_baseline_v2": judge_level(lv, mode)} for mode in ("none", *MODES)},
               "main_mode": MAIN}
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
