"""What do the surges the best simple rule misses look like? (hint for which outside data could help)

Rule: rank dongs by the recent 4-week share change (best rule in reports/combo, reports/neighbors).
At each test origin (same as reports/neighbors: from 2025-04-28, clean future, data to 2025-08-31):
  missed = true emerging (top 10% of the share change vs a year earlier) not in the predicted top 10%
  caught = true emerging that the rule also put in its top 10% (comparison group)
Fingerprint of each case, from daily data over the future window (day-level S4 corrected):
  excess_d       = dong's Seoul share on day d - its share on the same weekday 364 days earlier
  top3_conc      = share of the positive excess on the 3 biggest days, divided by 3/(days in window)
                   (1 = spread evenly; 5 = the top 3 days carry 5x their even share)
  weekend_frac   = share of the positive excess falling on Sat/Sun (2/7 = 0.29 if even)
  weeks_positive = share of weeks with positive excess (sustained rise -> close to 1)
  centroid       = where in the window the positive excess sits (0 = start, 1 = end)
  youth_minus_all= share change of ages 20-39 minus that of all ages (positive: the rise is mostly young)
  nb_resid_pct   = mean percentile of the 6 nearest dongs' unexplained change (0.5 = neighbors ordinary)
  spike_days     = local spike days in the window (reports/peaks rule, events before 2025-09)
Usage: python src/misses/run_miss_analysis.py <codex_root> <out_dir>
"""
import csv, json, os, sys
from datetime import timedelta
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gt_refine"))
import panel as P

ROOT, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
LAG = P.LAG
weeks, dongs, W, C = P.load_weekly_extended(ROOT)
n, N = W.shape
anom = P.anomaly_mask(weeks)
keep = P.size_floor(weeks, W)
kidx = np.where(keep)[0]
widx = {str(w): i for i, w in enumerate(weeks)}
dates, dd, Y, A = P.load_daily(ROOT)
assert dd == dongs
Yc, Ac = P.correct_s4_daily(dates, Y), P.correct_s4_daily(dates, A)
didx = {d: i for i, d in enumerate(dates)}
Sy = Yc / Yc.sum(1, keepdims=True)
NM = P.names()

info = {}
with open(os.path.join(P.HEAT, "data", "processed", "nametags", "01_행정동_목록.csv"), encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        info[r["dong_code8"]] = (float(r["lat"]), float(r["lon"]))
lat = np.array([info[dongs[j]][0] for j in kidx]); lon = np.array([info[dongs[j]][1] for j in kidx])
NB = []
for i in range(len(kidx)):
    d = np.hypot((lat - lat[i]) * 111.0, (lon - lon[i]) * 88.2); d[i] = np.inf
    NB.append(np.argsort(d)[:6])

spikes = {}
with open(os.path.join(P.HEAT, "reports", "peaks", "spike_events.csv"), encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        if r["citywide_day"] == "False":
            spikes.setdefault(r["dong"], set()).add(r["date"])
ref121, careet = P.ref_121(), set(P.CAREET) | set(P.SEONGSU)


def gwin(X, o_end, h):
    a = X[o_end - h + 1:o_end + 1].sum(0); b = X[o_end - h + 1 - LAG:o_end + 1 - LAG].sum(0)
    return np.log(a / a.sum()) - np.log(b / b.sum())


def window_share_change(X, d0, d1):
    a = X[d0:d1 + 1].sum(0); b = X[[didx[dates[i] - timedelta(days=364)] for i in range(d0, d1 + 1)]].sum(0)
    return np.log(a / a.sum()) - np.log(b / b.sum())


cases = []
for h in (4, 13):
    for o in [o for o in range(widx["2025-04-28"], n - h) if not anom[o + 1:o + 1 + h].any()]:
        g = gwin(C, o + h, h)[keep]
        pred = gwin(C, o, 4)[keep]
        tt, tp = P.topk(g), P.topk(pred)
        A_ = np.c_[np.ones(len(g)), pred]
        res = g - A_ @ np.linalg.lstsq(A_, g, rcond=None)[0]
        res_pct = P.rank(res) / (len(res) - 1)
        d0, d1 = didx[weeks[o + 1]], didx[weeks[o + h] + timedelta(days=6)]
        days = list(range(d0, d1 + 1))
        base = [didx[dates[i] - timedelta(days=364)] for i in days]
        g_y = window_share_change(Yc, d0, d1)[keep]; g_a = window_share_change(Ac, d0, d1)[keep]
        for i in tt:
            j = kidx[i]
            ex = Sy[days, j] - Sy[base, j]
            pos = np.clip(ex, 0, None)
            tot = pos.sum()
            order = np.argsort(-pos)
            wk = ex[: len(ex) // 7 * 7].reshape(-1, 7).sum(1)
            cases.append({
                "h": h, "origin": str(weeks[o]), "group": "caught" if i in tp else "missed",
                "dong": dongs[j], "name": NM.get(dongs[j], dongs[j]),
                "g_true": float(g[i]), "pred_rank_pct": float(P.rank(pred)[i] / (len(pred) - 1)),
                "top3_conc": float(pos[order[:3]].sum() / tot / (3 / len(days))) if tot > 0 else np.nan,
                "weekend_frac": float(pos[[k for k in range(len(days)) if dates[days[k]].weekday() >= 5]].sum() / tot) if tot > 0 else np.nan,
                "weeks_positive": float((wk > 0).mean()),
                "centroid": float((pos * np.arange(len(days))).sum() / tot / (len(days) - 1)) if tot > 0 else np.nan,
                "youth_minus_all": float(g_y[i] - g_a[i]),
                "nb_resid_pct": float(res_pct[NB[i]].mean()),
                "spike_days": len([d for d in spikes.get(dongs[j], ()) if str(dates[d0]) <= d <= str(dates[d1])]),
                "top3_days": " ".join(f"{dates[days[k]]}({'월화수목금토일'[dates[days[k]].weekday()]})" for k in order[:3]),
                "ref121": dongs[j] in ref121, "careet": dongs[j] in careet})

FIELDS = ["top3_conc", "weekend_frac", "weeks_positive", "centroid", "youth_minus_all", "nb_resid_pct", "spike_days"]
FLAGS = {"event-like (top3_conc >= 5)": lambda c: c["top3_conc"] >= 5,
         "weekend-heavy (weekend_frac >= 0.45)": lambda c: c["weekend_frac"] >= 0.45,
         "late rise (centroid >= 0.6)": lambda c: c["centroid"] >= 0.6,
         "sustained (weeks_positive >= 0.8)": lambda c: c["weeks_positive"] >= 0.8,
         "youth-specific (youth_minus_all >= 0.05)": lambda c: c["youth_minus_all"] >= 0.05,
         "neighbors also rose (nb_resid_pct >= 0.65)": lambda c: c["nb_resid_pct"] >= 0.65,
         "has local spike days": lambda c: c["spike_days"] > 0}
summary = {}
for h in (4, 13):
    summary[h] = {}
    for grp in ("missed", "caught"):
        cs = [c for c in cases if c["h"] == h and c["group"] == grp]
        summary[h][grp] = {"cases": len(cs), "distinct_dongs": len({c["dong"] for c in cs}),
                           "median": {f: round(float(np.nanmedian([c[f] for c in cs])), 3) for f in FIELDS},
                           "flag_share": {k: round(float(np.mean([bool(fn(c)) for c in cs])), 3) for k, fn in FLAGS.items()},
                           "share_ref121": round(float(np.mean([c["ref121"] for c in cs])), 3),
                           "share_careet": round(float(np.mean([c["careet"] for c in cs])), 3)}
# distinct missed cases at h=4 (4-week windows do not overlap much): strongest per dong
best = {}
for c in cases:
    if c["h"] == 4 and c["group"] == "missed" and (c["dong"] not in best or c["g_true"] > best[c["dong"]]["g_true"]):
        best[c["dong"]] = c
top_cases = sorted(best.values(), key=lambda c: -c["g_true"])[:25]

with open(os.path.join(OUT, "cases.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(cases[0])); w.writeheader()
    for c in cases:
        w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in c.items()})
json.dump({"summary": summary, "top_missed_h4": top_cases}, open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=2, default=float)
print(json.dumps(summary, ensure_ascii=False, indent=1))
for c in top_cases:
    print(c["origin"], c["name"], "g=%.2f" % c["g_true"], "conc=%.1f wkend=%.2f wpos=%.2f cen=%.2f youth=%.3f nb=%.2f spk=%d" % (
        c["top3_conc"], c["weekend_frac"], c["weeks_positive"], c["centroid"], c["youth_minus_all"], c["nb_resid_pct"], c["spike_days"]), c["top3_days"])
