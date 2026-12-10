"""Holiday alignment inside the level baseline (reports/partial_pool).

Baseline: y_hat(t) = M + w_j (LY(t) - M), M = mean of the last 13 weeks at the origin. LY(t) is either
  t-52       the week 52 weeks earlier (current)
  aligned    panel.holiday_ref_week(t) (src/holiday: holiday weeks map to last year's holiday at the same offset)
w: 0.5 (midterm 1:1) or per-dong w pulled toward the pooled value (lam=4), fit walk-forward with the same LY rule.
Same setup as reports/partial_pool: 13 weeks ahead, origins with >= 10 earlier origins, target weeks in an
anomaly window not scored, S4-corrected inputs, raw truth, data to 2025-08-31, all dongs. Also checks that
panel.holiday_ref_week matches the mapping in run_holiday_align.py.
Usage: python src/holiday/run_baseline_aligned.py <codex_root> <out_dir>
"""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gt_refine"))
import panel as P

ROOT, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
LAG, H, LAM = P.LAG, 13, 4
weeks, dongs, W, C = P.load_weekly_extended(ROOT)
n, N = W.shape
mask = P.anomaly_mask(weeks)
m23 = W[[i for i, w in enumerate(weeks) if w.year == 2023]].mean(0)
widx = {w: i for i, w in enumerate(weeks)}
REF = {"t-52": {t: t - LAG for t in range(LAG, n)},
       "aligned": {t: widx[P.holiday_ref_week(weeks[t])] for t in range(LAG, n)}}
moved = {t for t in range(LAG, n) if REF["aligned"][t] != t - LAG}


def pool(num, S, lam):
    cg = num.sum() / S.sum()
    k = S / (S + lam * np.median(S))
    return cg + k * (num / S - cg)


out = {"weeks_moved": [str(weeks[t]) + " <- " + str(weeks[REF["aligned"][t]]) for t in sorted(moved)]}
res = {}
for rule, ref in REF.items():
    L = {}
    for o in range(LAG + 12, n - H):
        T = [t for t in range(o + 1, o + H + 1) if not mask[t]]
        if T:
            L[o] = (C[o - 12:o + 1].mean(0), C[[ref[t] for t in T]], W[T], np.array([t in moved for t in T]))
    ev = [o for o in L if sum(p + H <= o for p in L) >= 10]
    acc = {}
    for o in ev:
        tr = [p for p in L if p + H <= o]
        D = np.vstack([(L[p][1] - L[p][0]) / m23 for p in tr]); E = np.vstack([(L[p][2] - L[p][0]) / m23 for p in tr])
        ws = {"1:1": np.full(N, 0.5), "per-dong w (lam=4)": pool((D * E).sum(0), (D ** 2).sum(0), LAM)}
        M, LY, Y, mv = L[o]
        for m, w in ws.items():
            ae = np.abs(Y - (M + w * (LY - M))).sum(1)
            a = acc.setdefault(m, {"ae": 0.0, "ac": 0.0, "ae_moved": 0.0, "ac_moved": 0.0, "n_moved": 0, "per_origin": []})
            a["ae"] += ae.sum(); a["ac"] += Y.sum(); a["ae_moved"] += ae[mv].sum(); a["ac_moved"] += Y[mv].sum(); a["n_moved"] += int(mv.sum())
            a["per_origin"].append(ae.sum() / Y.sum())
    res[rule] = {m: {"WAPE": round(a["ae"] / a["ac"], 4), "WAPE_holiday_related_weeks": round(a["ae_moved"] / a["ac_moved"], 4),
                     "holiday_related_target_weeks": a["n_moved"], "per_origin": a["per_origin"]} for m, a in acc.items()}
    out["origins"] = len(ev); out["range"] = [str(weeks[ev[0]]), str(weeks[ev[-1]])]
for m in ("1:1", "per-dong w (lam=4)"):
    a, b = np.array(res["t-52"][m].pop("per_origin")), np.array(res["aligned"][m].pop("per_origin"))
    res["aligned"][m]["origins_better_equal_worse_vs_t-52"] = [int((b < a - 1e-12).sum()), int((abs(b - a) <= 1e-12).sum()), int((b > a + 1e-12).sum())]
out["results"] = res
json.dump(out, open(os.path.join(OUT, "baseline_aligned.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
