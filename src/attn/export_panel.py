"""Export the weekly panel for the attention models (config/jaemin_plan.yaml) in neuralforecast long format.

One file per input correction (s4, none, legacy = /1.52, perdong), data to panel.DATA_END (2025-08-25 week), no
2025-09.. and no 2026 data. Columns:
  unique_id, ds (Monday of the week), y = log1p(weekly daily mean, corrected), y_raw = raw daily mean (truth),
  available_mask = 0 on anomaly-window weeks (no loss there),
  futr: ly_log (log1p of the holiday-aligned same week last year, corrected; 2023 weeks: the dong's 2023 mean) and
        ly_missing, hol_pre / hol_week / hol_post (seollal or chuseok offset), fixed_hol (weekday fixed-date holidays),
        in_term, term_start, woy_sin, woy_cos,
  hist: lead13_ly_log, lead13_hol_week (the same known values 13 weeks ahead, for TimeXer, which takes no future
        inputs), chg4, chg13 (log share change vs a year earlier), chg26_39 (log share change 26..39 weeks earlier),
  static: size_log (2023 mean), type_0..type_3 (k-means on the 2023 weekly share profile).
Usage: python src/attn/export_panel.py <codex_root> <out_dir>
"""
import os, sys
from datetime import date, timedelta
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gt_refine"))
import panel as P

ROOT, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
weeks, dongs, W, C = P.load_weekly_extended(ROOT)          # to DATA_END
n, N = W.shape
widx = {w: i for i, w in enumerate(weeks)}
mask = P.anomaly_mask(weeks)
dates, dd, Y, _ = P.load_daily(ROOT)
win1 = np.array([P.DAY_ANOMALIES[0][0] <= x <= P.DAY_ANOMALIES[0][1] for x in dates]); Ym = Y.copy(); Ym[win1] /= 1.52
cols = [dd.index(c) for c in dongs]
CORR = {"s4": C, "none": W}
for k, Yc in (("legacy", Ym), ("perdong", P.correct_s4_daily(dates, Y, pull=0.0))):
    CORR[k] = P.weekly(dates, Yc)[1][:, cols]

# calendar (known in advance)
FIXED = {(1, 1), (3, 1), (5, 5), (6, 6), (8, 15), (10, 3), (10, 9), (12, 25)}
def cal(w):
    h = P._TOUCH.get(w)
    off = h[1] if h else None
    days = [w + timedelta(days=k) for k in range(5)]
    term = any((date(d.year, 3, 2) <= d < date(d.year, 3, 2) + timedelta(weeks=16)) or
               (date(d.year, 9, 1) <= d < date(d.year, 9, 1) + timedelta(weeks=16)) for d in days)
    start = any(d.month == 3 and d.day <= 7 for d in days)
    woy = w.isocalendar()[1]
    return {"hol_pre": float(off == -1), "hol_week": float(off == 0), "hol_post": float(off == 1),
            "fixed_hol": float(sum((d.month, d.day) in FIXED for d in days)), "in_term": float(term), "term_start": float(start),
            "woy_sin": np.sin(2 * np.pi * woy / 52.18), "woy_cos": np.cos(2 * np.pi * woy / 52.18)}
CAL = {w: cal(w) for w in weeks + [weeks[-1] + timedelta(weeks=k) for k in range(1, 14)]}

# static: size and a 4-group type from the 2023 weekly share profile
i23 = [i for i, w in enumerate(weeks) if w.year == 2023]
m23 = W[i23].mean(0)
prof = (W[i23] / W[i23].sum(1, keepdims=True)); prof = prof / prof.mean(0)
from sklearn.cluster import KMeans
typ = KMeans(4, n_init=10, random_state=0).fit_predict(np.log(prof.T))
ref = {w: P.holiday_ref_week(w) for w in CAL}

def lsh(X, rows):
    s = X[rows].sum(0); return np.log(s / s.sum())

for name, X in CORR.items():
    L = np.log1p(X)
    S = np.log(X / X.sum(1, keepdims=True))
    rows = []
    for t, w in enumerate(weeks):
        r = ref[w]; ly_ok = r in widx
        ly = L[widx[r]] if ly_ok else np.log1p(m23)
        w13 = w + timedelta(weeks=13); r13 = ref[w13]
        lead = L[widx[r13]] if r13 in widx else np.log1p(m23)
        chg4 = S[max(0, t - 3):t + 1].mean(0) - (S[t - 55:t - 51].mean(0) if t >= 55 else S[max(0, t - 3):t + 1].mean(0))
        chg13 = S[max(0, t - 12):t + 1].mean(0) - (S[t - 64:t - 51].mean(0) if t >= 64 else S[max(0, t - 12):t + 1].mean(0))
        chg26 = S[t - 26] - S[t - 39] if t >= 39 else np.zeros(N)
        c, c13 = CAL[w], CAL[w13]
        rows.append(pd.DataFrame({"unique_id": dongs, "ds": pd.Timestamp(w), "y": L[t], "y_raw": W[t],
                                  "available_mask": float(not mask[t]), "ly_log": ly, "ly_missing": float(not ly_ok),
                                  **{k: v for k, v in c.items()}, "lead13_ly_log": lead, "lead13_hol_week": c13["hol_week"],
                                  "chg4": chg4, "chg13": chg13, "chg26_39": chg26}))
    df = pd.concat(rows, ignore_index=True)
    df.to_csv(os.path.join(OUT, f"panel_{name}.csv.gz"), index=False, float_format="%.6f")
# future calendar rows (13 weeks after the data end) so futr_df can be built for the last origins
fut = pd.DataFrame([{"ds": pd.Timestamp(w), **c} for w, c in CAL.items() if w > weeks[-1]])
fut.to_csv(os.path.join(OUT, "calendar_after_end.csv"), index=False)
stat = pd.DataFrame({"unique_id": dongs, "size_log": np.log(m23), **{f"type_{k}": (typ == k).astype(float) for k in range(4)}})
stat.to_csv(os.path.join(OUT, "static.csv"), index=False)
print("weeks", n, "dongs", N, "types", np.bincount(typ).tolist(), "files", sorted(os.listdir(OUT)))
