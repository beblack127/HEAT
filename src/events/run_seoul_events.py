"""Do Seoul's culture events help predict emerging dongs beyond the recent 4-week change?

Events: 서울시 문화행사 정보 (Seoul Open Data OA-23041), downloaded 2026-11-28, kept rows starting by
2025-12-31 (events ending in 2026 clipped to 2025-12-31; 2026 rows dropped without inspection).
Local file: data/raw/seoul_events/events_to2025.csv (git-ignored).
Each event is put in the dong whose centroid is nearest to its coordinates, among dongs of the same gu.
Features for the target window (days of the h future weeks), each compared with the same days a year earlier
(log1p(count now) - log1p(count a year earlier)):
  short   events lasting <= 3 days that start in the window
  fest    festivals (분류 starts with 축제) that start in the window
  days    event-days in the window (each event counts at most 31 days)
Two versions:
  known   only events registered (신청일) on or before the origin date - what a forecaster could know
  oracle  all events in the window - an upper bound (uses information not available at the origin)
Setup as in reports/neighbors: weekly 20-39, purposes 4+5+7, data to 2025-08-31, day-level S4, dongs above
the size floor, test origins from 2025-04-28 with clean future, refit at each origin.
Usage: python src/events/run_seoul_events.py <codex_root> <out_dir>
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

# ---------- events -> dongs ----------
info = {}
with open(os.path.join(P.HEAT, "data", "processed", "nametags", "01_행정동_목록.csv"), encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        info[r["dong_code8"]] = (float(r["lat"]), float(r["lon"]), r["gu"])
dpos = {c: j for j, c in enumerate(dongs)}
lat = np.array([info[c][0] for c in dongs]); lon = np.array([info[c][1] for c in dongs]); gu = np.array([info[c][2] for c in dongs])
EV = []
unmapped = 0
with open(os.path.join(P.HEAT, "data", "raw", "seoul_events", "events_to2025.csv"), encoding="utf-8") as f:
    for r in csv.DictReader(f):
        try:
            a, b = float(r["경도(Y좌표)"]), float(r["위도(X좌표)"])
        except ValueError:
            unmapped += 1; continue
        la, lo = (a, b) if 33 < a < 39 else (b, a)
        if not (37.4 < la < 37.75 and 126.7 < lo < 127.25):
            unmapped += 1; continue
        cand = np.where(gu == r["자치구"])[0]
        if len(cand) == 0:
            cand = np.arange(N)
        d = np.hypot((lat[cand] - la) * 111.0, (lon[cand] - lo) * 88.2)
        s, e = date.fromisoformat(r["start"]), date.fromisoformat(r["end"])
        reg = r["신청일"][:10]
        EV.append({"j": int(cand[np.argmin(d)]), "start": s, "end": min(e, s + timedelta(days=30)),
                   "dur": (e - s).days + 1, "fest": r["분류"].startswith("축제"),
                   "reg": date.fromisoformat(reg) if reg[:2] == "20" else s, "name": r["공연/행사명"]})


def counts(d0, d1, known_by=None):
    """per-dong (short, fest, days) for events in [d0, d1]; known_by: only events registered by that date"""
    out = np.zeros((3, N))
    for ev in EV:
        if known_by is not None and ev["reg"] > known_by:
            continue
        if d0 <= ev["start"] <= d1:
            out[0, ev["j"]] += ev["dur"] <= 3
            out[1, ev["j"]] += ev["fest"]
        lo_, hi_ = max(d0, ev["start"]), min(d1, ev["end"])
        if lo_ <= hi_:
            out[2, ev["j"]] += (hi_ - lo_).days + 1
    return out


def ev_feats(o, h, version):
    d0, d1 = weeks[o + 1], weeks[o + h] + timedelta(days=6)
    kb = weeks[o] + timedelta(days=6) if version == "known" else None
    now = counts(d0, d1, kb)
    # last year's window: everything that happened is known by the origin
    prev = counts(d0 - timedelta(days=364), d1 - timedelta(days=364))
    return (np.log1p(now) - np.log1p(prev)).T[keep], now.T[keep]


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
EVN = ["ev_short", "ev_fest", "ev_days"]
cache = {}


def EVF(o, h, v):
    if (o, h, v) not in cache:
        cache[(o, h, v)] = ev_feats(o, h, v)
    return cache[(o, h, v)]


rows, beyond, fixed = [], [], {}
for h in (4, 8, 13):
    tests = [o for o in range(widx["2025-04-28"], n - h) if not anom[o + 1:o + 1 + h].any()]
    for o in tests:
        g = gwin(o + h, h)[keep]
        tt = P.topk(g)
        A_ = np.c_[np.ones(len(g)), OWN[o][:, :2]]
        res = g - A_ @ np.linalg.lstsq(A_, g, rcond=None)[0]
        for v in ("known", "oracle"):
            F, _ = EVF(o, h, v)
            for k, name in enumerate(EVN):
                if F[:, k].std() > 0:
                    beyond.append({"h": h, "origin": str(weeks[o]), "version": v, "feature": name,
                                   "spearman_beyond_own": P.spearman(F[:, k], res), "dongs_nonzero": int((F[:, k] != 0).sum())})
        train = list(range(O_MIN, o - h + 1))
        ytr = np.concatenate([z(gwin(p + h, h)[keep]) for p in train])
        models = {"change_4w": None, "linear own (4)": "own", "linear own + events (known)": "known",
                  "linear own + events (oracle)": "oracle"}
        for m, v in models.items():
            if v is None:
                pred = OWN[o][:, 1]
            else:
                mk = lambda p: OWN[p] if v == "own" else np.c_[OWN[p], zc(EVF(p, h, v)[0])]
                b = np.linalg.lstsq(np.vstack([mk(p) for p in train]), ytr, rcond=None)[0]
                pred = mk(o) @ b
                fixed.setdefault((h, m), []).append(b)
            rows.append({"h": h, "origin": str(weeks[o]), "model": m, "spearman": P.spearman(pred, g),
                         "emerging_P@10": len(P.topk(pred) & tt) / len(tt)})

# event counts for the dongs most often missed in reports/misses (h=13), oracle, first test origin window
o0 = widx["2025-04-28"]
_, now13 = EVF(o0, 13, "oracle")
_, known13 = EVF(o0, 13, "known")
kd = [dongs[j] for j in kidx]
watch = ["종로구 삼청동", "종로구 청운효자동", "종로구 사직동", "송파구 오륜동", "송파구 잠실2동", "동작구 신대방2동",
         "성동구 성수2가3동", "마포구 염리동", "용산구 서빙고동"]
by_name = {NM.get(c, c): c for c in kd}
watch_out = {nm: {"oracle_short_fest_days": now13[kd.index(by_name[nm])].astype(int).tolist(),
                  "known_short_fest_days": known13[kd.index(by_name[nm])].astype(int).tolist()} for nm in watch if nm in by_name}

with open(os.path.join(OUT, "scores_by_origin.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
    for r in rows:
        w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
ev23 = [e for e in EV if e["start"] >= date(2023, 1, 1)]
summary = {"events_mapped": len(EV), "events_unmapped": unmapped, "events_2023_2025": len(ev23),
           "events_per_year": {y: sum(e["start"].year == y for e in EV) for y in range(2021, 2026)},
           "share_registered_28d_before": round(float(np.mean([(e["start"] - e["reg"]).days >= 28 for e in ev23])), 3),
           "by_h": {}, "beyond_own": {}, "watch_dongs_2025-04-28_h13": watch_out}
for h in (4, 8, 13):
    hs = [r for r in rows if r["h"] == h]
    summary["by_h"][h] = {"test_origins": len({r["origin"] for r in hs}),
                          **{m: {"emerging_P@10": round(float(np.mean([r["emerging_P@10"] for r in hs if r["model"] == m])), 3),
                                 "spearman": round(float(np.mean([r["spearman"] for r in hs if r["model"] == m])), 3)}
                             for m in dict.fromkeys(r["model"] for r in hs)},
                          "event_coef_known": np.round(np.mean(fixed[(h, "linear own + events (known)")], 0)[4:], 3).tolist(),
                          "event_coef_oracle": np.round(np.mean(fixed[(h, "linear own + events (oracle)")], 0)[4:], 3).tolist()}
    summary["beyond_own"][h] = {f"{v}:{f}": {"mean": round(float(np.mean(x)), 3), "min_max": [round(float(min(x)), 3), round(float(max(x)), 3)],
                                             "dongs_nonzero_mean": round(float(np.mean([b["dongs_nonzero"] for b in beyond if b["h"] == h and b["version"] == v and b["feature"] == f])), 1)}
                                for v in ("known", "oracle") for f in EVN
                                for x in [[b["spearman_beyond_own"] for b in beyond if b["h"] == h and b["version"] == v and b["feature"] == f]] if x}
json.dump(summary, open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=1))
