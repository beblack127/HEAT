"""Audience-friendly numbers for the final presentation (2026-12-01), from the same backtests as the reports.

Emerging (13 weeks, 34 masked origins, S4 input, raw truth, size floor minus count-transfer dongs, as reports/masked/
notransfer): for momentum, change_4w, blend and 준혁 ridge v2_final (saved forecasts, junhyeok-common runs/s4):
  top10_in_top10pct  of the 10 dongs ranked first, how many end up in the true top 10%
  top10_rose         of those 10, how many actually gained Seoul share (truth > 0)
  top10_change_pct   mean actual share change of those 10 (exp(truth) - 1), next to the median of all dongs
  all_share_rose     share of all dongs that gained share (what 10 random picks would give)
  P@10 / lift        of the top 10% picks (about 32), the share in the true top 10%; lift = P@10 / 0.10 (random)
  recall_top20pct    of the true top 10%, the share inside the predicted top 20%
Level (13 weeks, 40 origins, 424 dongs, baseline_v2 = per-dong w lam=4 + holiday-aligned same week last year, built
as src/site_prep/run_uncertainty.py 'aligned'; masked weeks not scored): per dong and origin, the error of the
13-week mean (|mean actual - mean forecast| / mean actual); share of dong-origins within 5 / 10 / 20 %; weekly WAPE;
the same for 'same week last year' (aligned) and 'recent 13-week mean'.
Each number: mean over origins and the 10-90% range across origins. No 2026 data; data to 2025-08.
Usage: python src/audience/run_audience_metrics.py <codex_root> <ridge_runs_s4_dir> <out_dir>
"""
import csv, json, math, os, sys
from datetime import date, timedelta
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gt_refine"))
import panel as P

ROOT, RUNS, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
LAG, H, LAM = P.LAG, 13, 4
COL = "ridge|base_lag0_aligned+holiday+festival_sens+semester+semester_amp|blend_aligned_level"

weeks, dongs, W, C = P.load_weekly_extended(ROOT, end=None)
n = len(weeks)
widx = {w: i for i, w in enumerate(weeks)}
I_END = widx[P.DATA_END]
keep = P.size_floor(weeks, W)
KD = np.array(dongs)[keep]
mask = P.anomaly_mask(weeks)
ok = np.array([not mask[t] and (t < LAG or not mask[t - LAG]) for t in range(n)])
TR = P.load_transfers()
lsh = lambda X, rows: np.log(X[rows].sum(0) / X[rows].sum())
summ = lambda v: {"mean": round(float(np.mean(v)), 3), "p10": round(float(np.percentile(v, 10)), 3), "p90": round(float(np.percentile(v, 90)), 3)}


def ridge_pred(o, S):
    f = os.path.join(RUNS, f"ridge_{weeks[o] + timedelta(days=6)}.csv.gz")
    if not os.path.exists(f):
        return None
    d = pd.read_csv(f, dtype={"unit": str}, usecols=["unit", "week_end", COL])
    d["wk"] = pd.to_datetime(d.week_end).dt.date - timedelta(days=6)
    pred = d.pivot(index="wk", columns="unit", values=COL).reindex(index=[weeks[t] for t in S], columns=dongs).to_numpy(float)
    s = pred.sum(0)
    return np.log(s / s.sum()) - lsh(W, [t - LAG for t in S])


# ---------------- emerging ----------------
rows = []
for o in range(12 + LAG, I_END - H + 1):
    S = [t for t in range(o + 1, o + H + 1) if ok[t]]
    if len(S) < math.ceil(H / 2):
        continue
    km = ~np.isin(KD, list(P.transfer_affected(weeks, o, H, TR)))
    g = (lsh(W, S) - lsh(W, [t - LAG for t in S]))[keep][km]
    yo4 = lsh(C, range(o - 3, o + 1)) - lsh(C, range(o - 3 - LAG, o + 1 - LAG))
    yo13 = lsh(C, range(o - 12, o + 1)) - lsh(C, range(o - 12 - LAG, o + 1 - LAG))
    bs = lsh(C, range(o - 3 - LAG, o + 1 - LAG)) - lsh(C, range(o + 1 - LAG, o + H + 1 - LAG))
    preds = {"momentum": yo13, "change_4w": yo4, "blend": yo4 + 0.25 * bs}
    rp = ridge_pred(o, S)
    if rp is not None:
        preds["ridge"] = rp
    tt = P.topk(g)
    for m, p in preds.items():
        p = p[keep][km]
        order = np.argsort(-p, kind="stable")
        t10 = order[:10]
        rows.append({"origin": str(weeks[o]), "method": m, "top10_in_top10pct": len(set(t10) & tt), "top10_rose": int((g[t10] > 0).sum()),
                     "top10_change_pct": float(np.mean(np.expm1(g[t10])) * 100), "all_median_change_pct": float(np.median(np.expm1(g)) * 100), "all_share_rose": float((g > 0).mean()),
                     "P@10": len(P.topk(p) & tt) / len(tt), "recall_top20pct": len(P.topk(p, 0.2) & tt) / len(tt)})
em = pd.DataFrame(rows)
em.to_csv(os.path.join(OUT, "emerging_by_origin.csv"), index=False, float_format="%.4f")
out = {"emerging": {}}
for m, d in em.groupby("method"):
    out["emerging"][m] = {"origins": len(d), **{k: summ(d[k]) for k in ("top10_in_top10pct", "top10_rose", "top10_change_pct", "all_median_change_pct", "all_share_rose", "P@10", "recall_top20pct")},
                          "lift": round(float(d["P@10"].mean() / 0.10), 1)}

# ---------------- level ----------------
REF = lambda t: widx[P.holiday_ref_week(weeks[t])]
m23 = W[[i for i, w in enumerate(weeks) if w.year == 2023]].mean(0)
L = {}
for o in range(LAG + 12, I_END - H + 1):
    T = [t for t in range(o + 1, o + H + 1) if not mask[t]]
    if T:
        L[o] = (C[o - 12:o + 1].mean(0), C[[REF(t) for t in T]], W[T])
ev = [o for o in L if sum(p + H <= o for p in L) >= 10]
lv = {k: {"err13": [], "wape": []} for k in ("baseline_v2", "same_week_last_year", "recent_13w_mean")}
for o in ev:
    tr = [p for p in L if p + H <= o]
    D = np.vstack([(L[p][1] - L[p][0]) / m23 for p in tr]); E = np.vstack([(L[p][2] - L[p][0]) / m23 for p in tr])
    num, Sx = (D * E).sum(0), (D ** 2).sum(0)
    cg = num.sum() / Sx.sum()
    w = cg + Sx / (Sx + LAM * np.median(Sx)) * (num / Sx - cg)
    M, LY, Y = L[o]
    for k, F in (("baseline_v2", M + w * (LY - M)), ("same_week_last_year", LY), ("recent_13w_mean", np.broadcast_to(M, Y.shape))):
        lv[k]["err13"].append(np.abs(Y.mean(0) - F.mean(0)) / Y.mean(0))
        lv[k]["wape"].append(np.abs(Y - F).sum() / Y.sum())
out["level"] = {"origins": len(ev), "dongs": len(dongs)}
for k, v in lv.items():
    e = np.vstack(v["err13"])
    out["level"][k] = {"weekly_WAPE": summ(v["wape"]), "median_13w_mean_error": round(float(np.median(e)), 3),
                       **{f"share_within_{q}pct": round(float((e <= q / 100).mean()), 3) for q in (5, 10, 20)},
                       "share_within_10pct_by_origin": summ((e <= 0.10).mean(1))}
json.dump(out, open(os.path.join(OUT, "audience_metrics.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
