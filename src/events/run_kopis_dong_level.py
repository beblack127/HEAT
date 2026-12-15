"""Per-dong view: in the dongs that hold big halls, does knowing the performance schedule improve that
dong's own weekly forecast? (the Seoul-wide ranking check in run_kopis_events.py averages this away)
출처: (재)예술경영지원센터 공연예술통합전산망(www.kopis.or.kr)

Dongs: the 9 dongs above the size floor with a hall of >= 5,000 seats, plus the dongs with the most
seat-days at any hall (top 10 by 2023-2025 seat-days).
Weekly series: 20-39, purposes 4+5+7, day-level S4 corrected, data to 2025-08-31.
Baseline forecast for week t made at origin 2025-04-28 (weeks 2025-05-05 .. 2025-08-25):
  same week last year x the dong's year-over-year ratio over the 13 weeks to the origin
Event-adjusted: baseline x exp(beta * d_t), d_t = (seat-days in week t - seat-days in week t-52) / (7 x the
dong's 2023 mean daily arrivals). beta is fitted on training weeks (2024-01 .. 2025-04, anomaly weeks left
out) with the residual log year-over-year change of each week, pooled over the dongs (one beta), and also
per dong. Oracle: the test weeks' schedules are taken as known.
Usage: python src/events/run_kopis_dong_level.py <codex_root> <out_dir>
"""
import csv, json, os, sys
from datetime import date, timedelta
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2]]
ROOT, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
# reuse the venue matching and data loading of run_kopis_events.py without running its evaluation
src = open(os.path.join(HERE, "run_kopis_events.py"), encoding="utf-8").read()
ns = {"__file__": os.path.join(HERE, "run_kopis_events.py")}
exec(compile(src.split("def counts(d0, d1):")[0], "run_kopis_events_head", "exec"), ns)
P, weeks, dongs, C, PF, keep, NM, LAG, BIG = (ns[k] for k in ("P", "weeks", "dongs", "C", "PF", "keep", "NM", "LAG", "BIG"))
n, N = C.shape
anom = P.anomaly_mask(weeks)
widx = {str(w): i for i, w in enumerate(weeks)}

# weekly seat-days and big-hall days per dong
SD = np.zeros((n, N)); BD = np.zeros((n, N))
for p in PF:
    for i, w in enumerate(weeks):
        lo_, hi_ = max(w, p["start"]), min(w + timedelta(days=6), p["end"])
        if lo_ <= hi_:
            k = (hi_ - lo_).days + 1
            SD[i, p["j"]] += k * p["seats"]
            if p["seats"] >= BIG:
                BD[i, p["j"]] += k
y23 = [i for i, w in enumerate(weeks) if w.year == 2023]
size = C[y23].mean(0)                                  # mean daily arrivals 2023
big = sorted({p["j"] for p in PF if p["seats"] >= BIG and keep[p["j"]]})
top_sd = [j for j in np.argsort(-SD.sum(0)) if keep[j]][:10]
D = list(dict.fromkeys(big + top_sd))

o = widx["2025-04-28"]
test = list(range(o + 1, n))
train = [t for t in range(widx["2024-01-01"], o + 1) if not anom[t] and not anom[t - LAG]]
d = (SD - np.vstack([np.zeros((LAG, N)), SD[:-LAG]])) / (7 * size)   # seat-day change, relative to dong size
r = np.full((n, N), np.nan)
r[LAG:] = np.log(C[LAG:] / C[:-LAG])
# residual yoy change: minus the dong's median over training weeks (slow trend)
res = r - np.nanmedian(r[train], axis=0)


def fit(js):
    x = np.concatenate([d[train, j] for j in js]); yv = np.concatenate([res[train, j] for j in js])
    m = np.isfinite(yv)
    return float((x[m] * yv[m]).sum() / max((x[m] ** 2).sum(), 1e-12))


beta_pool = fit(D)
yoy13 = np.log(C[o - 12:o + 1].sum(0) / C[o - 12 - LAG:o + 1 - LAG].sum(0))
rows = []
for j in D:
    b_j = fit([j])
    Y = C[test, j]
    base = C[[t - LAG for t in test], j] * np.exp(yoy13[j])
    adj_p = base * np.exp(beta_pool * d[test, j])
    adj_j = base * np.exp(b_j * d[test, j])
    wape = lambda F: float(np.abs(F - Y).sum() / Y.sum())
    ev_weeks = int((SD[test, j] > 0).sum())
    rows.append({"dong": NM.get(dongs[j], dongs[j]), "big_hall": j in big, "mean_daily_arrivals_2023": int(size[j]),
                 "test_weeks_with_performances": ev_weeks, "big_days_test": int(BD[test, j].sum()), "big_days_same_weeks_2024": int(BD[[t - LAG for t in test], j].sum()),
                 "WAPE_base": round(wape(base), 4), "WAPE_events_pooled": round(wape(adj_p), 4), "WAPE_events_own_beta": round(wape(adj_j), 4),
                 "beta_own": round(b_j, 3),
                 "corr_train_resid_vs_seatday_change": round(float(np.corrcoef(d[train, j], np.nan_to_num(res[train, j]))[0, 1]), 3) if d[train, j].std() > 0 else None})
rows.sort(key=lambda x: (not x["big_hall"], x["dong"]))
with open(os.path.join(OUT, "dong_level.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
json.dump({"beta_pooled": round(beta_pool, 3), "train_weeks": len(train), "test_weeks": [str(weeks[test[0]]), str(weeks[test[-1]])], "dongs": rows},
          open(os.path.join(OUT, "dong_level.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("beta pooled", round(beta_pool, 3), "train weeks", len(train))
for x in rows:
    print(x)
