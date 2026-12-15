"""Stage 1 of the search pipeline: do weekly searches by ages 19-39 rise before visits do?

Search: NAVER DataLab search trend, weekly, ages 19-39 (codes 3-6), 2022-01 .. 2025-08, the 566 keyword groups
(place name x visit-intent words), one anchor (문래) per request (src/search/collect_datalab.py).
Local file: data/raw/search_weekly_2039/검색량_묶음별_주별.csv (git-ignored).
Dong index: same rule as src/search/compute_dong_search.py - usable links, groups excluded by the team's
quality file, weights renormalised within each dong and tier, tiers averaged. Weekly groups with a 2022 mean
below 1 (1% of the anchor) or 26+ zero weeks in 2022 are also dropped.
Search features at origin o (search known through week o, i.e. the week before the target window; also
tested with 4 and 17 weeks of extra delay):
  s_g4     4-week Seoul share of search vs the same 4 weeks a year earlier (log)
  s_g13    the same over 13 weeks
  s_surge  last 4 weeks' log share minus the mean of the 26 weeks before, in units of their std
Visits as in reports/neighbors (20-39, purposes 4+5+7, data to 2025-08-31, day-level S4, size floor).
Checks
  A. lead-lag: across dongs, rank correlation of search YoY change in week t-k with visit YoY change in week t
  B. beyond own: rank correlation with what the 4-week visit change and momentum leave unexplained
  C. linear model own (4) + search, emerging P@10 and top-20% capture, at test origins from 2025-04-28
  D. missed cases (reports/misses): did search rise before the visits?
Usage: python src/search_stage1/run_search_stage1.py <codex_root> <out_dir>
"""
import csv, json, os, sys
from datetime import date, timedelta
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
ls = np.log(C / C.sum(1, keepdims=True))
O_MIN = 12 + LAG
NM = P.names()
H_ = P.HEAT

# ---------- search -> dong x week ----------
ser = {}
for r in csv.DictReader(open(os.path.join(H_, "data", "raw", "search_weekly_2039", "검색량_묶음별_주별.csv"), encoding="utf-8-sig")):
    ser.setdefault(r["keyword_group_id"], {})[r["period"]] = float(r["index"])
sweeks = sorted({p for v in ser.values() for p in v})
SG = {g: np.array([v.get(p, 0.0) for p in sweeks]) for g, v in ser.items()}
y22 = [i for i, p in enumerate(sweeks) if p.startswith("2022")]
excl = {r["keyword_group_id"] for r in csv.DictReader(open(os.path.join(H_, "data", "processed", "search", "검색어묶음_품질.csv"), encoding="utf-8-sig")) if r["excluded"] == "1"}
low = {g for g, v in SG.items() if v[y22].mean() < 1.0 or (v[y22] <= 0).sum() >= 26}
links = {}
for r in csv.DictReader(open(os.path.join(H_, "data", "processed", "nametags", "04_행정동_이름표_연결표.csv"), encoding="utf-8-sig")):
    if r["usable"] == "1" and r["keyword_group_id"] in SG and r["keyword_group_id"] not in excl | low:
        links.setdefault((r["dong_code8"], r["tier"]), []).append((r["keyword_group_id"], float(r["weight"])))
dong_tiers = {}
for (c, t), lst in links.items():
    wsum = sum(w for _, w in lst)
    if wsum > 0:
        dong_tiers.setdefault(c, []).append(sum(w / wsum * SG[g] for g, w in lst))
S = np.full((n, N), np.nan)      # search index aligned to visit weeks (Monday keys)
spos = {p: i for i, p in enumerate(sweeks)}
for j, c in enumerate(dongs):
    if c in dong_tiers:
        v = np.mean(dong_tiers[c], axis=0)
        S[:, j] = [v[spos[str(w)]] if str(w) in spos else np.nan for w in weeks]
has = ~np.isnan(S).any(0)
Sx = np.where(has, S, 0.0) + 1e-3                    # tiny floor so log share is defined
Sx[:, ~has] = np.nan
tot = np.nansum(Sx[:, has], axis=1, keepdims=True)
lss = np.log(Sx / tot)
cov_keep = int((has & keep).sum())


def s_feats(o):
    out = np.full((N, 3), np.nan)
    a4, b4 = Sx[o - 3:o + 1].sum(0), Sx[o - 3 - LAG:o + 1 - LAG].sum(0)
    a13, b13 = Sx[o - 12:o + 1].sum(0), Sx[o - 12 - LAG:o + 1 - LAG].sum(0)
    out[:, 0] = np.log(a4 / np.nansum(a4[has])) - np.log(b4 / np.nansum(b4[has]))
    out[:, 1] = np.log(a13 / np.nansum(a13[has])) - np.log(b13 / np.nansum(b13[has]))
    rec, past = lss[o - 3:o + 1].mean(0), lss[o - 29:o - 3]
    out[:, 2] = (rec - past.mean(0)) / np.maximum(past.std(0), 1e-6)
    return out[keep]


def slope(Y):
    t = np.arange(len(Y)) - (len(Y) - 1) / 2
    return (t[:, None] * (Y - Y.mean(0))).sum(0) / (t ** 2).sum()


def gwin(X, o_end, h):
    a = X[o_end - h + 1:o_end + 1].sum(0); b = X[o_end - h + 1 - LAG:o_end + 1 - LAG].sum(0)
    return np.log(a / a.sum()) - np.log(b / b.sum())


def zc(X):
    X = np.where(np.isnan(X), np.nanmean(X, 0), X)     # dongs without search -> average (neutral)
    sd = X.std(0); sd[sd == 0] = 1
    return (X - X.mean(0)) / sd


z = lambda v: (v - v.mean()) / v.std()
OWN = {o: zc(np.c_[gwin(C, o, 13), gwin(C, o, 4), slope(ls[o - 12:o + 1]), slope(ls[o - 25:o + 1])][keep]) for o in range(O_MIN, n)}
SF = {o: s_feats(o) for o in range(O_MIN, n)}
SN = ["s_g4", "s_g13", "s_surge"]
hk = has[keep]

# ---------- A. lead-lag ----------
lead = {}
r_v = np.full((n, N), np.nan); r_s = np.full((n, N), np.nan)
r_v[LAG:] = ls[LAG:] - ls[:-LAG]
r_s[LAG:] = lss[LAG:] - lss[:-LAG]
sel = keep & has
for k in range(-8, 9):
    vals = []
    for t in range(LAG + 8, n - 8):
        if anom[t] or anom[t - LAG] or anom[t - k] or anom[t - k - LAG]:
            continue
        vals.append(P.spearman(r_s[t - k, sel], r_v[t, sel]))
    lead[k] = round(float(np.mean(vals)), 3) if vals else None

# ---------- B, C ----------
rows, beyond = [], []
for h in (4, 8, 13):
    tests = [o for o in range(widx["2025-04-28"], n - h) if not anom[o + 1:o + 1 + h].any()]
    for o in tests:
        g = gwin(C, o + h, h)[keep]
        tt = P.topk(g); top20 = P.topk(g, 0.2)
        A_ = np.c_[np.ones(len(g)), OWN[o][:, :2]]
        res = g - A_ @ np.linalg.lstsq(A_, g, rcond=None)[0]
        for delay in (0, 4, 17):
            F = SF[o - delay]
            for k, nm_ in enumerate(SN):
                m = hk & np.isfinite(F[:, k])
                beyond.append({"h": h, "delay": delay, "feature": nm_, "r": P.spearman(F[m, k], res[m]), "r_raw": P.spearman(F[m, k], g[m])})
        train = list(range(O_MIN + 29, o - h + 1))
        ytr = np.concatenate([z(gwin(C, p + h, h)[keep]) for p in train])
        for mname, cols, delay in (("change_4w", None, 0), ("linear own (4)", [], 0), ("linear own + search (no delay)", [0, 1, 2], 0),
                                   ("linear own + search (4-week delay)", [0, 1, 2], 4)):
            if cols is None:
                pred = OWN[o][:, 1]
            else:
                mk = lambda p: np.c_[OWN[p], zc(SF[p - delay][:, cols])] if cols else OWN[p]
                b = np.linalg.lstsq(np.vstack([mk(p) for p in train]), ytr, rcond=None)[0]
                pred = mk(o) @ b
            tp = P.topk(pred)
            rows.append({"h": h, "origin": str(weeks[o]), "model": mname, "spearman": P.spearman(pred, g),
                         "emerging_P@10": len(tp & tt) / len(tt), "true_top10_in_pred_top20": len(P.topk(pred, 0.2) & tt) / len(tt)})

# ---------- D. missed cases ----------
miss_rows = []
mc = os.path.join(H_, "reports", "misses", "cases.csv")
kd = [dongs[j] for j in kidx]
for r in csv.DictReader(open(mc, encoding="utf-8-sig")):
    if r["h"] != "13" or r["dong"] not in kd:
        continue
    o = widx[r["origin"]]; i = kd.index(r["dong"])
    if not hk[i]:
        continue
    F = SF[o]
    pct = lambda col: float(P.rank(np.where(np.isnan(F[:, col]), -np.inf, F[:, col]))[i] / (len(F) - 1))
    miss_rows.append({"group": r["group"], "dong": r["name"], "origin": r["origin"], "s_g4_pct": pct(0), "s_surge_pct": pct(2)})
miss_sum = {gname: {"cases": len([m for m in miss_rows if m["group"] == gname]),
                    "median_s_g4_pct": round(float(np.median([m["s_g4_pct"] for m in miss_rows if m["group"] == gname])), 3),
                    "median_s_surge_pct": round(float(np.median([m["s_surge_pct"] for m in miss_rows if m["group"] == gname])), 3),
                    "share_s_g4_top20pct": round(float(np.mean([m["s_g4_pct"] >= 0.8 for m in miss_rows if m["group"] == gname])), 3)}
            for gname in ("missed", "caught") if any(m["group"] == gname for m in miss_rows)}

with open(os.path.join(OUT, "scores_by_origin.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
    for r in rows:
        w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
summary = {"groups_total": len(SG), "groups_dropped_quality": len(excl & set(SG)), "groups_dropped_low_weekly_2039": len(low - excl),
           "dongs_with_search_above_floor": cov_keep, "dongs_above_floor": int(keep.sum()),
           "lead_lag_search_k_weeks_before_visits": lead, "by_h": {}, "missed_vs_caught_h13": miss_sum}
for h in (4, 8, 13):
    hs = [r for r in rows if r["h"] == h]
    summary["by_h"][h] = {"test_origins": len({r["origin"] for r in hs}),
                          **{m: {k: round(float(np.mean([r[k] for r in hs if r["model"] == m])), 3) for k in ("emerging_P@10", "true_top10_in_pred_top20", "spearman")}
                             for m in dict.fromkeys(r["model"] for r in hs)},
                          "beyond_own": {f"{f}@delay{d}": round(float(np.mean([b["r"] for b in beyond if b["h"] == h and b["feature"] == f and b["delay"] == d])), 3)
                                         for d in (0, 4, 17) for f in SN},
                          "raw_corr": {f"{f}@delay{d}": round(float(np.mean([b["r_raw"] for b in beyond if b["h"] == h and b["feature"] == f and b["delay"] == d])), 3)
                                       for d in (0, 4, 17) for f in SN}}
json.dump(summary, open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=1))
