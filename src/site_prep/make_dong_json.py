"""Draft data files for the final dong page (schema: data/processed/site/SCHEMA.md).

Writes, for one forecast origin (default: the last clean week, P.DATA_END = 2025-08-25; team choice 2026-12-02: the page's
main origin is 2025-05-26, whose year-earlier weeks are clean and whose 13 target weeks can be compared with actual data):
  index.json  one row per dong for the map (forecast mean, range, emerging probability group, reliability)
  dongs.json  full record per dong: history, 13-week forecast with 80% range and its parts, emerging score and
              parts, reliability, holidays in the forecast weeks, last year's one-day peaks in the same weeks
Rules are the ones checked in reports/partial_pool and reports/site_prep (run_uncertainty.py, range variant C,
rank-group probabilities at 13 weeks); they are re-implemented here for a single origin.
Model: baseline only (per-dong w, lam=4). 준혁 ridge emerging values are attached under "models" from
data/processed/site/models/junhyeok_ridge_<origin>.json (branch junhyeok-common) when the file exists.
Everything fitted from the backtest (w, range errors, reliability, rank-group rates) uses only origins whose 13 target
weeks ended by the origin. When the target weeks are inside the data (origin <= DATA_END - 13 weeks), each dong also
gets "actual": the weekly values and the emerging truth (masked weeks, as reports/masked).
Data issues: count transfers (not ranked) and non-seasonal level steps (data/processed/steps/steps.csv; ranked, flagged)
in the weeks the emerging score reads. Correction sensitivity: whether the blend rank is in the top 10% under all four
input corrections (none, /1.52, per-dong, S4).
Usage: python src/site_prep/make_dong_json.py <codex_root> <out_dir> [origin YYYY-MM-DD]
"""
import csv, json, math, os, sys
from datetime import timedelta
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "gt_refine"))
import panel as P

ROOT, OUT = sys.argv[1], sys.argv[2]
from datetime import date
ORIGIN = date.fromisoformat(sys.argv[3]) if len(sys.argv) > 3 else P.DATA_END
os.makedirs(OUT, exist_ok=True)
LAG, H, LAM, K = P.LAG, 13, 4, 52
weeks, dongs, W, C = P.load_weekly_extended(ROOT, merge=True)   # 용신동, 개포3동 joined across code changes
n, N = W.shape
O = weeks.index(ORIGIN)                       # forecast origin
HAS_ACTUAL = O + H <= n - 1
keep = P.size_floor(weeks, W)
mask = P.anomaly_mask(weeks)
ok = np.array([not mask[t] and (t < LAG or not mask[t - LAG]) for t in range(n)])
m23 = W[[i for i, w in enumerate(weeks) if w.year == 2023]].mean(0)
names = P.names()
names.setdefault("11230536", "동대문구 용신동(신설동·용두동)")
fw = [weeks[O] + timedelta(days=7 * s) for s in range(1, H + 1)]   # forecast weeks (Monday keys)
widx = {w: i for i, w in enumerate(weeks)}
ref = lambda w: widx[P.holiday_ref_week(w)]   # 'same week last year', aligned to 설·추석 (reports/holiday)


def pool(num, S, lam):
    cg = num.sum() / S.sum()
    k = S / (S + lam * np.median(S))
    return cg + k * (num / S - cg)


# ---- level: per-dong w (fit on all ended origins), range C from walk-forward errors of earlier origins ----
L = {}
for o in range(LAG + 12, n - H):
    T = [t for t in range(o + 1, o + H + 1) if not mask[t]]
    if T:
        L[o] = (C[o - 12:o + 1].mean(0), C[[ref(weeks[t]) for t in T]], W[T], np.array([t - o for t in T]))


def fit_w(o):
    tr = [p for p in L if p + H <= o]
    D = np.vstack([(L[p][1] - L[p][0]) / m23 for p in tr]); E = np.vstack([(L[p][2] - L[p][0]) / m23 for p in tr])
    return pool((D * E).sum(0), (D ** 2).sum(0), LAM)


ev = [o for o in L if sum(p + H <= o for p in L) >= 10 and o + H <= O]   # only targets ended by the origin
R, steps = [], []
for o in ev:
    M, LY, Y, st = L[o]
    w = fit_w(o)
    R.append(np.log(np.maximum(Y, 1e-6) / np.maximum(M + w * (LY - M), 1e-6))); steps.append(st)
allR = np.vstack(R); allS = np.concatenate(steps)
v_pool = np.mean(allR ** 2)
sj = np.sqrt((allR.shape[0] * np.mean(allR ** 2, 0) + K * v_pool) / (allR.shape[0] + K))
q = {s: np.quantile((allR[allS == s] / sj).ravel(), [0.1, 0.9]) for s in range(1, H + 1)}
w_now = fit_w(O)                               # every origin whose target ended by the origin week
M_now = C[O - 12:O + 1].mean(0)
LY_now = C[[ref(w) for w in fw]]
LY_raw = W[[ref(w) for w in fw]]               # same weeks before the anomaly correction (page shows both)
# how much the correction moves the dong's Seoul share in those weeks (Seoul-wide inflation cancels out; this is what
# changes the emerging comparison): S4 share / raw share - 1. The page warns at |gap| >= 10%.
LY_gap = (LY_now.sum(0) / LY_now.sum()) / (LY_raw.sum(0) / LY_raw.sum()) - 1
F = M_now + w_now * (LY_now - M_now)
LO = np.vstack([F[s - 1] * np.exp(sj * q[s][0]) for s in range(1, H + 1)])
HI = np.vstack([F[s - 1] * np.exp(sj * q[s][1]) for s in range(1, H + 1)])
ae =sum(np.abs(L[o][2] - (L[o][0] + fit_w(o) * (L[o][1] - L[o][0]))).sum(0) for o in ev)
ac = sum(L[o][2].sum(0) for o in ev)
past_wape = ae / ac
cut = np.quantile(past_wape, [1 / 3, 2 / 3])
label = np.digitize(past_wape, cut)


# ---- emerging at 13 weeks: blend score, rank, probability by rank group (all masked origins) ----
def lsh(X, rows):
    s = X[rows].sum(0); return np.log(s / s.sum())
r = lambda a, b: list(range(a, b + 1))
EDGES, GROUPS = [10, 20, 32, 48, 80, 10 ** 6], ["1-10", "11-20", "21-32", "33-48", "49-80", "81+"]
def blend_parts(o):
    yo4 = lsh(C, r(o - 3, o)) - lsh(C, r(o - 3 - LAG, o - LAG))
    bs = lsh(C, r(o - 3 - LAG, o - LAG)) - lsh(C, r(o + 1 - LAG, o + H - LAG))
    return yo4[keep], bs[keep]
TR = P.load_transfers()                       # clear count transfers between nearby dongs (find_transfers.py)
KD = np.array(dongs)[keep]
hits = {k: [] for k in range(6)}
for o in range(12 + LAG, O - H + 1):
    S = [t for t in range(o + 1, o + H + 1) if ok[t]]
    if len(S) < math.ceil(H / 2):
        continue
    m = ~np.isin(KD, list(P.transfer_affected(weeks, o, H, TR)))
    g = (lsh(W, S) - lsh(W, [t - LAG for t in S]))[keep][m]
    yo4, bs = blend_parts(o); pred = (yo4 + 0.25 * bs)[m]
    rk = np.empty(len(pred), int); rk[np.argsort(-pred)] = np.arange(1, len(pred) + 1)
    hit = np.isin(np.arange(len(g)), list(P.topk(g)))
    for k in range(6):
        hits[k].append(hit[np.searchsorted(EDGES, rk) == k])
rate = [float(np.concatenate(hits[k]).mean()) for k in range(6)]
yo4, bs = blend_parts(O); score = yo4 + 0.25 * bs
excl = np.isin(KD, list(P.transfer_affected(weeks, O, H, TR)))   # not ranked at this origin
rank = np.zeros(len(score), int)
ok_i = np.where(~excl)[0]
rank[ok_i[np.argsort(-score[ok_i])]] = np.arange(1, len(ok_i) + 1)
kidx = {j: i for i, j in enumerate(np.where(keep)[0])}
issues = {}
for w, up, dn in TR:
    issues.setdefault(up, []).append({"week": str(w), "partner": dn, "partner_name": names.get(dn, ""), "direction": "in"})
    issues.setdefault(dn, []).append({"week": str(w), "partner": up, "partner_name": names.get(up, ""), "direction": "out"})
band = lambda k: "high" if k == 0 else ("middle" if k <= 3 else "low")
# non-seasonal level steps (find_steps.py) in the weeks the emerging score reads: ranked, but flagged on the page
steps = {}
with open(os.path.join(os.path.dirname(HERE), "data", "processed", "steps", "steps.csv"), encoding="utf-8") as f:
    for row in csv.DictReader(f):
        if row["kind"] != "seasonal":
            steps.setdefault(row["dong"], []).append(row)
lo_w, hi_w = weeks[max(0, O - LAG - 12)], weeks[min(n - 1, O + H)] if O + H < n else weeks[O] + timedelta(weeks=H)
step_now = {c: [{"week": r_["week"], "ratio": float(r_["ratio"]), "kind": r_["kind"],
                 "pair_with": r_["pair_with"]} for r_ in rs if lo_w <= date.fromisoformat(r_["week"]) <= hi_w] for c, rs in steps.items()}
step_now = {c: v for c, v in step_now.items() if v}
# correction sensitivity of the blend rank (top 10% under all four input corrections)
dates_d, dd_d, Y_d, _ = P.load_daily(ROOT, merge=True)
win1 = np.array([P.DAY_ANOMALIES[0][0] <= x <= P.DAY_ANOMALIES[0][1] for x in dates_d]); Ym = Y_d.copy(); Ym[win1] /= 1.52
in_top = []
for Yc in (Y_d, Ym, P.correct_s4_daily(dates_d, Y_d, pull=0.0), P.correct_s4_daily(dates_d, Y_d)):
    _, X = P.weekly(dates_d, Yc)
    X = X[:, [dd_d.index(c) for c in dongs]]
    sc = ((lsh(X, r(O - 3, O)) - lsh(X, r(O - 3 - LAG, O - LAG))) + 0.25 * (lsh(X, r(O - 3 - LAG, O - LAG)) - lsh(X, r(O + 1 - LAG, O + H - LAG))))[keep]
    sc[excl] = -np.inf
    in_top.append(np.isin(np.arange(len(sc)), np.argsort(-sc)[:int(round(len(ok_i) * 0.1))]))
robust_top = np.all(in_top, axis=0); some_top = np.any(in_top, axis=0)
# actual (target weeks inside the data): weekly values and the emerging truth on masked weeks
if HAS_ACTUAL:
    S_now = [t for t in range(O + 1, O + H + 1) if ok[t]]
    g_now = (lsh(W, S_now) - lsh(W, [t - LAG for t in S_now]))[keep]
    g_rank = np.zeros(len(g_now), int); g_rank[ok_i[np.argsort(-g_now[ok_i])]] = np.arange(1, len(ok_i) + 1)
    g_top = set(ok_i[np.argsort(-g_now[ok_i])[:int(round(len(ok_i) * 0.1))]])
# 준혁 ridge emerging values for this origin (junhyeok-common, heat_ml/common/site_ridge.py)
ridge_p = os.path.join(os.path.dirname(HERE), "data", "processed", "site", "models", f"junhyeok_ridge_{weeks[O]}.json")
ridge = json.load(open(ridge_p, encoding="utf-8")) if os.path.exists(ridge_p) else None

# ---- context: holidays and last year's one-day peaks in the forecast weeks ----
hol_weeks = {}
for name, (_, days) in P.HOLIDAYS.items():
    for dd in days:
        hol_weeks.setdefault(str(dd - timedelta(days=dd.weekday())), set()).add(name)
peaks = {}
lo_d, hi_d = fw[0] - timedelta(days=364), fw[-1] + timedelta(days=6) - timedelta(days=364)
cand = {}                                    # best strong event candidate per (date, dong), src/site_prep/match_peak_events.py
pe = os.path.join(os.path.dirname(HERE), "data", "processed", "site", "peak_events.csv")
if os.path.exists(pe):
    with open(pe, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["strong"] == "1" and (row["date"], row["dong"]) not in cand:
                cand[(row["date"], row["dong"])] = {"name": row["event"], "source": row["source"], "place": row["place"], "candidate": True}
FIXED_HOL = {"01-01": "신정", "03-01": "삼일절", "05-05": "어린이날", "06-06": "현충일", "08-15": "광복절", "10-03": "개천절",
             "10-09": "한글날", "12-25": "성탄절"}                       # calendar facts, shown when no event matches
BUDDHA = {"2023-05-27": "부처님오신날", "2024-05-15": "부처님오신날", "2025-05-05": "부처님오신날",
          "2024-10-01": "국군의날(임시)", "2024-04-10": "국회의원 선거일", "2025-06-03": "대통령 선거일"}   # other dated holidays
def hol_name(s):
    return BUDDHA.get(s) or FIXED_HOL.get(s[5:])
with open(os.path.join(os.path.dirname(HERE), "reports", "peaks", "spike_events.csv"), encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        if (row["date"], row["dong"]) not in cand and hol_name(row["date"]):
            cand[(row["date"], row["dong"])] = {"name": hol_name(row["date"]) + " 공휴일", "source": "달력", "place": "", "candidate": False}
        if lo_d.isoformat() <= row["date"] <= hi_d.isoformat() and row["citywide_day"] == "False":
            peaks.setdefault(row["dong"], []).append({"date": row["date"], "ratio_to_usual": float(row["ratio"]),
                                                      "extra_people": int(float(row["extra_people"])),
                                                      "event": cand.get((row["date"], row["dong"]))})

# ---- write ----
UNIT = "daily mean arrivals, ages 20-39, purposes shopping/leisure/eating (4+5+7), Seoul living-mobility data"
meta = {"schema_version": "0.1-draft", "origin_week": str(weeks[O]), "data_end": str(weeks[O] + timedelta(days=6)),
        "forecast_weeks": [str(w) for w in fw], "unit": UNIT, "week_key": "Monday of a Monday-Sunday week",
        "model": "baseline_v2: recent 13-week mean + w_dong x (same week last year - recent mean), w pulled toward the pooled value (lam=4); "
                 "same week last year aligned to 설·추석 (panel.holiday_ref_week)",
        "range": "80%, from walk-forward log errors scaled per dong (reports/site_prep, variant C)",
        "emerging_probability_by_rank_13w": dict(zip(GROUPS, [round(x, 3) for x in rate])),
        "reliability_cut_points_wape": [round(float(x), 4) for x in cut],
        "forecast_scored": [bool(ok[O + s]) if O + s < n else bool(not mask[O + s - LAG]) for s in range(1, H + 1)],
        "has_actual": HAS_ACTUAL,
        "emerging_representative": "junhyeok_ridge" if ridge else "blend",
        "models": {"junhyeok_ridge": ridge["meta"]} if ridge else {},
        "notes": ["page origin chosen by the team on 2026-12-02 (main 2025-05-26, latest 2025-08-25 with data caution)",
                  "emerging representative: 준혁 ridge v2_final (config/selection_rule.yaml); blend kept for comparison",
                  "forecast_scored = false: the week a year earlier is in an anomaly window, so the emerging score leaves it out",
                  "dongs with a count transfer to or from a nearby dong in the weeks the emerging score reads are not ranked (data_issue)",
                  "peak event names are candidates matched by date and place from Seoul culture events and KOPIS "
                  "(src/site_prep/match_peak_events.py); confirm before relying on them",
                  "출처: (재)예술경영지원센터 공연예술통합전산망(www.kopis.or.kr)"]}
index, full = [], {}
for j, c in enumerate(dongs):
    em = None
    if keep[j] and not excl[kidx[j]]:
        i = kidx[j]; k = int(np.searchsorted(EDGES, rank[i]))
        em = {"horizon_weeks": H, "score": round(float(score[i]), 4), "rank": int(rank[i]), "of": int(len(ok_i)),
              "rank_group": GROUPS[k], "probability": round(rate[k], 3), "band": band(k),
              "parts": {"change_4w": round(float(yo4[i]), 4), "base_step_x0.25": round(float(0.25 * bs[i]), 4)},
              "correction": "robust_top" if robust_top[i] else ("some_top" if some_top[i] else "not_top")}
        if HAS_ACTUAL:
            em["actual"] = {"share_change": round(float(g_now[i]), 4), "rank": int(g_rank[i]), "in_true_top10pct": bool(i in g_top)}
    rel = {"past_wape": round(float(past_wape[j]), 4), "label": ["small", "middle", "large"][label[j]], "warn": bool(label[j] == 2)}
    fc = {"y_hat": [round(float(x), 1) for x in F[:, j]], "lo80": [round(float(x), 1) for x in LO[:, j]],
          "hi80": [round(float(x), 1) for x in HI[:, j]],
          "parts": {"recent_13w_mean": round(float(M_now[j]), 1), "same_week_last_year": [round(float(x), 1) for x in LY_now[:, j]],
                    "w_last_year": round(float(w_now[j]), 3),
                    "last_year_mean": round(float(LY_now[:, j].mean()), 1), "last_year_mean_raw": round(float(LY_raw[:, j].mean()), 1),
                    "last_year_share_gap": round(float(LY_gap[j]), 3)}}
    full[c] = {"code": c, "name": names.get(c, ""), "size_2023": round(float(m23[j]), 1), "in_emerging_set": bool(keep[j]),
               "history": {"y": [round(float(x), 1) for x in W[:, j]], "y_corrected": [round(float(x), 1) for x in C[:, j]]},
               "forecast": fc, "emerging": em, "reliability": rel,
               "data_issue": ({"count_transfers": issues.get(c, []), "level_steps": step_now.get(c, []),
                               "emerging_excluded": bool(keep[j] and excl[kidx[j]]),
                               "flag": bool(c in step_now or (keep[j] and excl[kidx[j]]))} if c in issues or c in step_now else None),
               "actual": {"y": [round(float(x), 1) for x in W[O + 1:O + H + 1, j]]} if HAS_ACTUAL else None,
               "models": {"junhyeok_ridge": {"emerging": ridge["dongs"][c]}} if ridge and ridge["dongs"].get(c) else {},
               "context": {"holiday_weeks": {w: sorted(v) for w, v in hol_weeks.items() if w in meta["forecast_weeks"]},
                           "last_year_peaks": peaks.get(c, [])}}
    index.append({"code": c, "name": names.get(c, ""), "y_hat_mean": round(float(F[:, j].mean()), 1),
                  "change_vs_recent": round(float(F[:, j].mean() / M_now[j] - 1), 3),
                  "emerging_band": em["band"] if em else None, "emerging_probability": em["probability"] if em else None,
                  "reliability_warn": rel["warn"], "data_issue": c in issues})
hist_meta = {"weeks": [str(w) for w in weeks], "anomaly_week": [bool(x) for x in mask]}
json.dump({"meta": meta, "dongs": index}, open(os.path.join(OUT, "index.json"), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
json.dump({"meta": meta, "history_axis": hist_meta, "dongs": full}, open(os.path.join(OUT, "dongs.json"), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
for c in ("11200690", "11440660", "11560540"):
    if c in full:
        s = dict(full[c]); s["history"] = {k: v[-4:] + ["..."] for k, v in s["history"].items()}
        json.dump({"meta": meta, "history_axis": {"weeks": hist_meta["weeks"][-4:] + ["..."]}, "dong": s},
                  open(os.path.join(OUT, f"sample_{c}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("origin", weeks[O], "dongs", N, "emerging set", int(keep.sum()), "rates", [round(x, 3) for x in rate])
print("holiday weeks in forecast", {w: sorted(v) for w, v in hol_weeks.items() if w in meta["forecast_weeks"]})
print("dongs with last-year peaks in window", len(peaks))
