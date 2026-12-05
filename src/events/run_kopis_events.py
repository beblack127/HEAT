"""Do large performances (KOPIS) help predict emerging dongs beyond the recent 4-week change?
출처: (재)예술경영지원센터 공연예술통합전산망(www.kopis.or.kr)

Data: data/raw/kopis/performances.csv, venues.csv (src/events/fetch_kopis.py; Seoul, 2023-01 .. 2025-08).
Matching: a performance's facility name is "시설명 (공연장명)". The venue is the longest venue name that the
performance's facility name starts with; the hall's seats come from the venue's hall list when the hall
name matches, otherwise the venue's largest hall. Each venue goes to the nearest dong centroid in its gu.
Features for the target window, each as log1p(now) - log1p(same days a year earlier):
  big_days   performance-days at halls with >= 5,000 seats
  big_seats  seat-days at those halls (seats x days)
  all_seats  seat-days at all halls (each performance counts at most 31 days)
KOPIS gives no announcement date, so this is the 'oracle' version (every performance in the window is
assumed known). It is an upper bound: if it does not help, schedules cannot help either.
Setup as in reports/neighbors (data to 2025-08-31, day-level S4, size floor, test origins from 2025-04-28).
Usage: python src/events/run_kopis_events.py <codex_root> <out_dir>
"""
import csv, json, os, re, sys
from datetime import date, timedelta
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gt_refine"))
import panel as P

ROOT, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
LAG, BIG = P.LAG, 5000
weeks, dongs, W, C = P.load_weekly_extended(ROOT)
n, N = W.shape
anom = P.anomaly_mask(weeks)
keep = P.size_floor(weeks, W)
kidx = np.where(keep)[0]
widx = {str(w): i for i, w in enumerate(weeks)}
ls = np.log(C / C.sum(1, keepdims=True))
O_MIN = 12 + LAG
NM = P.names()
RAW = os.path.join(P.HEAT, "data", "raw", "kopis")

info = {}
with open(os.path.join(P.HEAT, "data", "processed", "nametags", "01_행정동_목록.csv"), encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        info[r["dong_code8"]] = (float(r["lat"]), float(r["lon"]), r["gu"])
lat = np.array([info[c][0] for c in dongs]); lon = np.array([info[c][1] for c in dongs]); gu = np.array([info[c][2] for c in dongs])

# ---------- venues -> dongs ----------
V = {}
for r in csv.DictReader(open(os.path.join(RAW, "venues.csv"), encoding="utf-8")):
    try:
        la, lo = float(r["la"]), float(r["lo"])
    except ValueError:
        continue
    g = re.search(r"서울특별시\s+(\S+구)", r["adres"])
    cand = np.where(gu == g.group(1))[0] if g else np.arange(N)
    if len(cand) == 0:
        cand = np.arange(N)
    j = int(cand[np.argmin(np.hypot((lat[cand] - la) * 111.0, (lon[cand] - lo) * 88.2))])
    halls = {}
    for h in r["halls"].split(" | "):
        if ":" in h:
            nm_, s = h.rsplit(":", 1)
            s = s.replace(",", "").strip()          # seats come as "16,744"
            halls[nm_.strip()] = int(s) if s.isdigit() else 0
    ss = r["seatscale"].replace(",", "").strip()
    V[r["fcltynm"].strip()] = {"j": j, "halls": halls, "max": max(halls.values()) if halls else (int(ss) if ss.isdigit() else 0)}
names_by_len = sorted(V, key=len, reverse=True)


def match(fname):
    for vn in names_by_len:
        if fname.startswith(vn):
            hall = fname[len(vn):].strip()
            hall = hall[1:-1].strip() if hall.startswith("(") and hall.endswith(")") else hall
            v = V[vn]
            seats = v["halls"].get(hall)
            if seats is None:
                seats = next((s for hn, s in v["halls"].items() if hall and (hall in hn or hn in hall)), v["max"])
            return v["j"], seats
    return None, None


DET = {}   # hall names for performances at venues with a >= 5,000-seat hall (fetch_kopis.py details)
if os.path.exists(os.path.join(RAW, "perf_details.csv")):
    DET = {r["mt20id"]: r["fcltynm_detail"] for r in csv.DictReader(open(os.path.join(RAW, "perf_details.csv"), encoding="utf-8")) if r["fcltynm_detail"]}
PF, unmatched = [], 0
for r in csv.DictReader(open(os.path.join(RAW, "performances.csv"), encoding="utf-8")):
    j, seats = match(DET.get(r["mt20id"], r["fcltynm"]).strip())
    if j is None:
        unmatched += 1; continue
    s = date(*map(int, r["prfpdfrom"].split(".")))
    e = date(*map(int, r["prfpdto"].split(".")))
    PF.append({"j": j, "start": s, "end": min(e, s + timedelta(days=30)), "seats": seats, "name": r["prfnm"], "fac": r["fcltynm"]})


def counts(d0, d1):
    out = np.zeros((3, N))
    for p in PF:
        lo_, hi_ = max(d0, p["start"]), min(d1, p["end"])
        if lo_ <= hi_:
            k = (hi_ - lo_).days + 1
            if p["seats"] >= BIG:
                out[0, p["j"]] += k; out[1, p["j"]] += k * p["seats"]
            out[2, p["j"]] += k * p["seats"]
    return out


cache = {}


def EVF(o, h):
    if (o, h) not in cache:
        d0, d1 = weeks[o + 1], weeks[o + h] + timedelta(days=6)
        now, prev = counts(d0, d1), counts(d0 - timedelta(days=364), d1 - timedelta(days=364))
        cache[(o, h)] = ((np.log1p(now) - np.log1p(prev)).T[keep], now.T[keep], prev.T[keep])
    return cache[(o, h)]


def slope(Y):
    t = np.arange(len(Y)) - (len(Y) - 1) / 2
    return (t[:, None] * (Y - Y.mean(0))).sum(0) / (t ** 2).sum()


def gwin(o_end, h):
    a = C[o_end - h + 1:o_end + 1].sum(0); b = C[o_end - h + 1 - LAG:o_end + 1 - LAG].sum(0)
    return np.log(a / a.sum()) - np.log(b / b.sum())


def zc(X):
    sd = X.std(0); sd[sd == 0] = 1
    return (X - X.mean(0)) / sd


z = lambda v: (v - v.mean()) / v.std()
OWN = {o: zc(np.c_[gwin(o, 13), gwin(o, 4), slope(ls[o - 12:o + 1]), slope(ls[o - 25:o + 1])][keep]) for o in range(O_MIN, n)}
EVN = ["big_days", "big_seats", "all_seats"]
kd = [dongs[j] for j in kidx]
big_dongs = sorted({kd.index(dongs[p["j"]]) for p in PF if p["seats"] >= BIG and dongs[p["j"]] in kd})

rows, beyond, coefs, venue_rows = [], [], {}, []
for h in (4, 8, 13):
    tests = [o for o in range(widx["2025-04-28"], n - h) if not anom[o + 1:o + 1 + h].any()]
    for o in tests:
        g = gwin(o + h, h)[keep]
        tt = P.topk(g)
        A_ = np.c_[np.ones(len(g)), OWN[o][:, :2]]
        res = g - A_ @ np.linalg.lstsq(A_, g, rcond=None)[0]
        F, now, prev = EVF(o, h)
        for k, name in enumerate(EVN):
            if F[:, k].std() > 0:
                beyond.append({"h": h, "feature": name, "r": P.spearman(F[:, k], res)})
        # within big-venue dongs: does the change in big-venue days track the unexplained change?
        if len(big_dongs) >= 5:
            venue_rows.append({"h": h, "origin": str(weeks[o]), "r_big_days_vs_resid_in_venue_dongs": P.spearman(F[big_dongs, 0], res[big_dongs])})
        train = list(range(O_MIN, o - h + 1))
        ytr = np.concatenate([z(gwin(p + h, h)[keep]) for p in train])
        for m, cols in {"change_4w": None, "linear own (4)": [], "linear own + big venues": [0, 1], "linear own + all seats": [2]}.items():
            if cols is None:
                pred = OWN[o][:, 1]
            else:
                mk = lambda p: np.c_[OWN[p], zc(EVF(p, h)[0][:, cols])] if cols else OWN[p]
                b = np.linalg.lstsq(np.vstack([mk(p) for p in train]), ytr, rcond=None)[0]
                pred = mk(o) @ b
                coefs.setdefault((h, m), []).append(b)
            top = P.topk(pred)
            rows.append({"h": h, "origin": str(weeks[o]), "model": m, "spearman": P.spearman(pred, g),
                         "emerging_P@10": len(top & tt) / len(tt),
                         "recall_big_venue_dongs": (len(top & tt & set(big_dongs)) / len(tt & set(big_dongs))) if tt & set(big_dongs) else float("nan")})

# big venues and their dongs, with counts in 2025-05..08 vs 2024-05..08
d0, d1 = date(2025, 5, 5), date(2025, 8, 31)
c_now, c_prev = counts(d0, d1), counts(d0 - timedelta(days=364), d1 - timedelta(days=364))
venue_table = sorted([{"dong": NM.get(dongs[j], dongs[j]), "big_days_2025_05_08": int(c_now[0, j]), "big_days_2024_same": int(c_prev[0, j]),
                       "in_size_floor": bool(keep[j])} for j in set(p["j"] for p in PF if p["seats"] >= BIG)], key=lambda r: -r["big_days_2025_05_08"])
big_list = sorted({(p["fac"], p["seats"]) for p in PF if p["seats"] >= BIG}, key=lambda x: -x[1])

with open(os.path.join(OUT, "scores_by_origin.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
    for r in rows:
        w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
summary = {"performances_matched": len(PF), "performances_unmatched": unmatched, "venues": len(V),
           "big_halls": big_list[:30], "big_venue_dongs_in_floor": [NM.get(kd[i], kd[i]) for i in big_dongs],
           "venue_dongs_table": venue_table, "by_h": {}}
for h in (4, 8, 13):
    hs = [r for r in rows if r["h"] == h]
    summary["by_h"][h] = {"test_origins": len({r["origin"] for r in hs}),
                          **{m: {k: round(float(np.nanmean([r[k] for r in hs if r["model"] == m])), 3) for k in ("emerging_P@10", "spearman", "recall_big_venue_dongs")}
                             for m in dict.fromkeys(r["model"] for r in hs)},
                          "beyond_own": {f: round(float(np.mean([b["r"] for b in beyond if b["h"] == h and b["feature"] == f])), 3)
                                         for f in EVN if any(b["h"] == h and b["feature"] == f for b in beyond)},
                          "within_big_venue_dongs_r": round(float(np.nanmean([v["r_big_days_vs_resid_in_venue_dongs"] for v in venue_rows if v["h"] == h])), 3) if venue_rows else None,
                          "coef_big": np.round(np.mean(coefs[(h, "linear own + big venues")], 0)[4:], 3).tolist()}
json.dump(summary, open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=1))
