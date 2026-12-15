"""Data audit (2026-12-01): four checks for problems the evaluation could miss. Data to 2025-08 (panel.DATA_END);
check 1 also reads 2025-09..12 for reading only. No 2026 data.
1. Seoul weekly total: weeks whose year-on-year ratio (S4) is beyond x1.12, with anomaly / holiday flags.
2. Gaps: NaN, zero or negative days; one-week share drops below 40% of the 4 weeks around (size-floor dongs);
   days below 20% of the dong's 29-day median (level > 500).
3. S4 residual per anomaly window (size-floor dongs): share inside the window relative to the geometric mean of the
   6 clean weeks before and after, divided by the same ratio a year earlier (raw). Also the step across the window
   (after / before vs a year earlier).
4. Dong page (origin = week of 2025-08-25): blend top 10 / top 32 under the four input corrections.
Usage: python src/review/data_audit.py <codex_root> <out_json>
"""
import csv, json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gt_refine"))
import panel as P

ROOT, OUT = sys.argv[1], sys.argv[2]
res = {}
nm = {}
with open(os.path.join(P.HEAT, "data", "processed", "transfers", "adjacency.csv"), encoding="utf-8") as f:
    for r in csv.DictReader(f):
        nm[r["dong_a"]], nm[r["dong_b"]] = r["name_a"], r["name_b"]

# 1
w, d, W, C = P.load_weekly_extended(ROOT, end=None)
m, s, sc, H = P.anomaly_mask(w), W.sum(1), C.sum(1), set(P._TOUCH)
res["seoul_yoy_beyond_1.12"] = [{"week": str(w[t]), "yoy_raw": round(float(s[t] / s[t - 52]), 2), "yoy_s4": round(float(sc[t] / sc[t - 52]), 2),
                                 "anomaly": bool(m[t]), "anomaly_year_before": bool(m[t - 52]), "holiday": w[t] in H or w[t - 52] in H,
                                 "after_data_end": w[t] > P.DATA_END}
                                for t in range(52, len(w)) if abs(np.log(sc[t] / sc[t - 52])) > np.log(1.12)]
# 2
dates, dd, Y, _ = P.load_daily(ROOT)
w, d, W, C = P.load_weekly_extended(ROOT)
keep = P.size_floor(w, W)
S = C / C.sum(1, keepdims=True)
drops = [(str(w[t]), d[j]) for t in range(2, len(w) - 2) for j in np.where((S[t] / np.median(np.r_[S[t - 2:t], S[t + 1:t + 3]], 0) < 0.4) & keep)[0]]
med = np.array([np.median(Y[max(0, i - 14):i + 15], 0) for i in range(len(dates))])
dd_low = [(str(dates[i]), dd[j]) for i, j in np.argwhere((Y < 0.2 * med) & (med > 500))]
res["gaps"] = {"days": len(dates), "nan": int(np.isnan(Y).sum()), "zero": int((Y == 0).sum()), "negative": int((Y < 0).sum()),
               "one_week_drops_below_40pct": drops, "days_below_20pct_of_median": dd_low}
# 3
ix = {x: i for i, x in enumerate(w)}
kd = np.array(d)[keep]
sh = lambda X, rows: X[rows].sum(0) / X[rows].sum()
res["s4_residual"] = {}
for name, (a, b) in P.ANOMALIES.items():
    ia, ib = ix[a], ix[b]
    bef, aft, ins = [t for t in range(ia - 6, ia) if not m[t]], [t for t in range(ib + 1, ib + 7) if not m[t]], list(range(ia, ib + 1))
    ly = sh(W, [t - 52 for t in ins]) / np.sqrt(sh(W, [t - 52 for t in bef]) * sh(W, [t - 52 for t in aft]))
    out = {}
    for lab, X in (("raw", W), ("S4", C)):
        r = (sh(X, ins) / np.sqrt(sh(X, bef) * sh(X, aft)) / ly)[keep]
        out[lab] = {"median": round(float(np.median(r)), 3), "beyond_1.2": int((np.abs(np.log(r)) > np.log(1.2)).sum()),
                    "beyond_1.3": int((np.abs(np.log(r)) > np.log(1.3)).sum())}
        if lab == "S4":
            out["S4_worst"] = [(nm.get(kd[j], kd[j]), round(float(r[j]), 2)) for j in np.argsort(-np.abs(np.log(r)))[:6]]
    e = ((sh(C, aft) / sh(C, bef)) / (sh(W, [t - 52 for t in aft]) / sh(W, [t - 52 for t in bef])))[keep]
    out["edge_beyond_1.3"] = [(nm.get(kd[j], kd[j]), round(float(e[j]), 2)) for j in np.argsort(-np.abs(np.log(e))) if abs(np.log(e[j])) > np.log(1.3)]
    res["s4_residual"][name] = out
# 4
win1 = np.array([P.DAY_ANOMALIES[0][0] <= x <= P.DAY_ANOMALIES[0][1] for x in dates])
Ym = Y.copy(); Ym[win1] /= 1.52
corr = {"none": Y, "/1.52": Ym, "per-dong": P.correct_s4_daily(dates, Y, pull=0.0), "S4": P.correct_s4_daily(dates, Y)}
o, L, h = len(w) - 1, P.LAG, 13
lsh = lambda X, rows: np.log(X[rows].sum(0) / X[rows].sum())
lyT = list(range(o + 1 - L, o + h + 1 - L))
tops = {}
for k, Yc in corr.items():
    _, X = P.weekly(dates, Yc)
    score = ((lsh(X, range(o - 3, o + 1)) - lsh(X, range(o - 3 - L, o + 1 - L))) + 0.25 * (lsh(X, range(o - 3 - L, o + 1 - L)) - lsh(X, lyT)))[keep]
    order = np.argsort(-score)
    tops[k] = (set(order[:10]), set(order[:32]), [nm.get(kd[j], kd[j]) for j in order[:10]])
res["site_blend_by_correction"] = {"origin": str(w[o]), "year_before_target_anomaly_weeks": int(m[lyT].sum()),
                                   "year_before_4w_anomaly_weeks": int(m[o - 3 - L:o + 1 - L].sum()),
                                   "top10": {k: v[2] for k, v in tops.items()},
                                   "overlap_with_S4": {k: [len(v[0] & tops["S4"][0]), len(v[1] & tops["S4"][1])] for k, v in tops.items()}}
json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps({k: res[k] for k in ("seoul_yoy_beyond_1.12", "site_blend_by_correction")}, ensure_ascii=False, indent=1)[:3000])
