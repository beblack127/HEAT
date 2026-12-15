"""baseline_v2 with the step-adjusted history (experiments/v2_shift_plan_2026-12-06.md), 준혁 2026-12-06.

python -m heat_ml.common.score_v2_shift --out reports/shift/baseline_v2

baseline_v2 = M + w_j (LY - M) as heat_ml.common.score_lag.baseline_v2_lag (no lag: score_rule.baseline_v2).
Change points: heat_ml.level.detect_shifts on the S4 history through the info end (the origin without lag, the last
published week a(o) under a lag mode); weeks before a dong's change are multiplied by exp(shift_size). Every earlier
origin used to fit w_j is adjusted with its own detection.
  v2       no adjustment (must equal reports/release_lag baseline_v2)
  v2_ly    LY from the adjusted history
  v2_ly_m  LY and the 13-week mean M from the adjusted history
"""

import argparse
import json
from datetime import timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from heat_dl.s4 import LAG, Masked, S4Panel
from heat_ml.level import detect_shifts
from src.gt_refine.panel import holiday_ref_week

from .release_lag import MODES, last_known_week
from .score_lag import LagHistory
from .score_rule import blocks, mbb

ROOT = Path(__file__).resolve().parents[2]
H, LAM = 13, 4
VARIANTS = ("v2", "v2_ly", "v2_ly_m")


def make(panel, M, LH):
    """Returns forecasts(mode, variant) -> {origin index: (13 x dongs)}, factor(ia), info_end(o, mode)."""
    weeks, W, n = M.weeks, M.W, M.n
    widx = {w: i for i, w in enumerate(weeks)}
    ref = lambda t: widx[pd.Timestamp(holiday_ref_week((weeks[t] - timedelta(days=6)).date())) + timedelta(days=6)]
    m23 = W[[i for i, w in enumerate(weeks) if w.year == 2023]].mean(0)

    @lru_cache(maxsize=None)
    def factor(ia):
        """(n x dongs) multipliers and the set of dongs with a change, as detected at week index ia."""
        end = weeks[ia]
        found = detect_shifts(panel.s4.loc[:end], end).reindex(M.dongs)
        f = np.ones((n, len(M.dongs)))
        hit = found.shift_week.notna().to_numpy()
        for j in np.flatnonzero(hit):
            f[np.asarray(weeks < found.shift_week.iloc[j]), j] = np.exp(found.shift_size.iloc[j])
        return f, frozenset(np.array(M.dongs)[hit])

    def info_end(o, mode):
        return o if mode == "none" else int(weeks.get_loc(last_known_week(weeks[o])))

    def forecasts(mode, variant):
        L = {}
        for o in range(LAG + 12, n - H):
            T = [t for t in range(o + 1, o + H + 1) if not M.mask[t]]
            if not T:
                continue
            X, e = LH.at(o, mode)
            f = factor(info_end(o, mode))[0] if variant != "v2" else np.ones_like(X)
            Xm = X * f if variant == "v2_ly_m" else X
            L[o] = (np.nanmean(Xm[e - 12:e + 1], axis=0), (M.C * f)[[ref(t) for t in T]], W[T], T)
        ev = [o for o in L if sum(p + H <= o for p in L) >= 10]
        out = {}
        for o in ev:
            a = info_end(o, mode)
            tr = [p for p in L if p + H <= a]
            D = np.vstack([(L[p][1] - L[p][0]) / m23 for p in tr])
            E = np.vstack([(L[p][2] - L[p][0]) / m23 for p in tr])
            num, S = (D * E).sum(0), (D ** 2).sum(0)
            cg = num.sum() / S.sum()
            w = cg + S / (S + LAM * np.median(S)) * (num / S - cg)
            Mo, LYo = L[o][0], L[o][1]
            F = np.full((H, len(Mo)), np.nan)
            for i, t in enumerate(L[o][3]):
                F[t - o - 1] = Mo + w * (LYo[i] - Mo)
            out[o] = F
        return out

    return forecasts, factor, info_end


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    panel = S4Panel()
    M = Masked(panel)
    LH = LagHistory(M)
    weeks, W = M.weeks, M.W
    forecasts, factor, info_end = make(panel, M, LH)
    rows = []
    for mode in ("none", *MODES):
        fc = {v: forecasts(mode, v) for v in VARIANTS}
        for o in fc["v2"]:
            origin = weeks[o]
            t = np.arange(o + 1, o + H + 1)
            Y = W[t]
            notr = ~np.isin(M.dongs, list(M.transfer_affected(o, H)))
            sh = notr & np.isin(M.dongs, list(factor(info_end(o, mode))[1]))
            for part, dm in (("all", notr), ("shifted", sh)):
                sel = (~M.mask[t])[:, None] & dm[None, :] & np.isfinite(fc["v2"][o])
                for v in VARIANTS:
                    rows.append({"mode": mode, "part": part, "origin": origin, "candidate": v, "n_dongs": int(dm.sum()),
                                 "abs_err": float(np.abs(Y - fc[v][o])[sel].sum()), "actual": float(Y[sel].sum())})
    lv = pd.DataFrame(rows)
    lv["wape"] = 100 * lv.abs_err / lv.actual
    lv.to_csv(args.out / "level_by_origin.csv", index=False, encoding="utf-8-sig")

    old = pd.read_csv(ROOT / "reports/release_lag/level_by_origin.csv", parse_dates=["origin"])
    ridge_none = pd.read_csv(ROOT / "reports/shift/level_by_origin.csv", parse_dates=["origin"])
    ridge_lag = pd.read_csv(ROOT / "reports/shift/release_lag/level_by_origin.csv", parse_dates=["origin"])
    summary = {}
    for mode in ("none", *MODES):
        la = lv.loc[lv["mode"].eq(mode) & lv.part.eq("all")]
        p = la.pivot(index="origin", columns="candidate", values="wape")
        base_old = old.loc[old["mode"].eq(mode) & old.candidate.eq("baseline_v2")].set_index("origin").wape
        r = (ridge_none.loc[ridge_none.part.eq("all") & ridge_none.candidate.eq("ref_adjust")] if mode == "none" else
             ridge_lag.loc[ridge_lag["mode"].eq(mode) & ridge_lag.part.eq("all") & ridge_lag.candidate.eq("ref_adjust")])
        p["ridge ref_adjust"] = r.set_index("origin").wape.reindex(p.index)
        sh = lv.loc[lv["mode"].eq(mode) & lv.part.eq("shifted")]
        res = {"check_v2_matches_release_lag": float((p["v2"] - base_old.reindex(p.index)).abs().max()),
               "origins": len(p), "shifted_dongs_min_max": [int(sh.n_dongs.min()), int(sh.n_dongs.max())],
               "mean_wape": p.mean().round(3).to_dict(),
               "shifted_pooled_wape": sh.groupby("candidate").apply(lambda x: 100 * x.abs_err.sum() / x.actual.sum(),
                                                                    include_groups=False).round(3).to_dict()}
        for c in ("v2_ly", "v2_ly_m", "ridge ref_adjust"):
            d = (p["v2"] - p[c]).to_numpy()
            lo, hi, share = mbb(d)
            bl = blocks(list(p.index), d)
            res[f"{c}_vs_v2"] = {"diff": round(float(d.mean()), 4),
                                 "better_equal_worse": [int((d > 1e-9).sum()), int((abs(d) <= 1e-9).sum()), int((d < -1e-9).sum())],
                                 "blocks": bl, "bootstrap_95": [round(lo, 4), round(hi, 4)], "bootstrap_share_better": round(share, 3),
                                 "passes": bool(d.mean() > 0 and share >= 0.90 and bl[0] >= bl[2])}
        summary[mode] = res
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
