"""Draft data files for the final dong page (schema: data/processed/site/SCHEMA.md).

Writes, for one forecast origin (default: the last clean week, P.DATA_END = 2025-08-25):
  index.json  one row per dong for the map (forecast mean, range, emerging probability group, reliability)
  dongs.json  full record per dong: history, 13-week forecast with 80% range and its parts, emerging score and
              parts, reliability, holidays in the forecast weeks, last year's one-day peaks in the same weeks
Rules are the ones checked in reports/partial_pool and reports/site_prep (run_uncertainty.py, range variant C,
rank-group probabilities at 13 weeks); they are re-implemented here for a single origin.
Model: baseline only (per-dong w, lam=4). Other models are added under "models" in the same shape.
Usage: python src/site_prep/make_dong_json.py <codex_root> <out_dir>
"""
import csv, json, math, os, sys
from datetime import timedelta
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "gt_refine"))
import panel as P

ROOT, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
LAG, H, LAM, K = P.LAG, 13, 4, 52
weeks, dongs, W, C = P.load_weekly_extended(ROOT, merge=True)   # 용신동, 개포3동 joined across code changes
n, N = W.shape
O = n - 1                                     # forecast origin = last week of data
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


ev = [o for o in L if sum(p + H <= o for p in L) >= 10]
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
for o in range(12 + LAG, n - H):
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
        "notes": ["draft: forecast origin and model to be decided by the team",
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
              "parts": {"change_4w": round(float(yo4[i]), 4), "base_step_x0.25": round(float(0.25 * bs[i]), 4)}}
    rel = {"past_wape": round(float(past_wape[j]), 4), "label": ["small", "middle", "large"][label[j]], "warn": bool(label[j] == 2)}
    fc = {"y_hat": [round(float(x), 1) for x in F[:, j]], "lo80": [round(float(x), 1) for x in LO[:, j]],
          "hi80": [round(float(x), 1) for x in HI[:, j]],
          "parts": {"recent_13w_mean": round(float(M_now[j]), 1), "same_week_last_year": [round(float(x), 1) for x in LY_now[:, j]],
                    "w_last_year": round(float(w_now[j]), 3)}}
    full[c] = {"code": c, "name": names.get(c, ""), "size_2023": round(float(m23[j]), 1), "in_emerging_set": bool(keep[j]),
               "history": {"y": [round(float(x), 1) for x in W[:, j]], "y_corrected": [round(float(x), 1) for x in C[:, j]]},
               "forecast": fc, "emerging": em, "reliability": rel,
               "data_issue": {"count_transfers": issues[c], "emerging_excluded": bool(keep[j] and excl[kidx[j]])} if c in issues else None,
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
