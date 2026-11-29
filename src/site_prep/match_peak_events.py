"""Candidate event names for one-day peaks (reports/peaks/spike_events.csv), from local event lists.

Sources (local, git-ignored raw files already downloaded):
  Seoul culture events (OA-23041): data/raw/seoul_events/events_to2025.csv  (name, place, lat/lon, start, end)
  KOPIS performances: data/raw/kopis/perf_details.csv + venues.csv          (performance, hall, venue lat/lon, dates)
    출처: (재)예술경영지원센터 공연예술통합전산망(www.kopis.or.kr)
An event is a candidate for a peak when its point lies inside the peak's dong (map outlines from
maps/HEAT_system.html) and its date range covers the peak day. Candidates are ranked by shortest run first (a one-day
event explains a one-day peak better than a months-long exhibition), then KOPIS venues by seat count. Runs longer
than 31 days are dropped. strong = 1 for a KOPIS performance at a venue of BIG_SEATS+ seats, or a Seoul event whose
name marks a crowd event (CROWD words: 축제, 불꽃, 박람회 ...), in both cases with a run of at most 7 days. Small
one-day programmes (a lecture, a class) cannot explain a peak of twice the usual level, so they are kept in the
file but not shown. Only strong candidates are shown on the dong page. These are candidates for a person to confirm,
not verified causes.
Writes data/processed/site/peak_events.csv (one row per peak and candidate, rank 1 = best).
Usage: python src/site_prep/match_peak_events.py
"""
import csv, json, os, re
from datetime import date

HEAT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MAXRUN = 31
BIG_SEATS = 3000                               # KOPIS venue seats for a performance that can move a dong's daily total
CROWD = ("축제", "페스타", "페스티벌", "불꽃", "카운트다운", "제야", "퍼레이드", "마라톤", "박람회", "페어", "엑스포", "한마당", "연등", "등축제")
src = open(os.path.join(HEAT, "maps", "HEAT_system.html"), encoding="utf-8").read()
feats = json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>', src, re.S).group(1))["dongs"]["features"]


def polys(g):
    return [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]


def inside(x, y, ring):
    c = False
    for i in range(len(ring)):
        x1, y1 = ring[i - 1]; x2, y2 = ring[i]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            c = not c
    return c


SHAPES = [(f["properties"]["dong_code8"], polys(f["geometry"])) for f in feats]


def dong_of(lon, lat):
    for code, ps in SHAPES:
        for p in ps:
            if inside(lon, lat, p[0]) and not any(inside(lon, lat, h) for h in p[1:]):
                return code
    return None


d = lambda s: date.fromisoformat(s.replace(".", "-")[:10])
events = []   # (dong, start, end, name, place, source, seats)
with open(os.path.join(HEAT, "data", "raw", "seoul_events", "events_to2025.csv"), encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        try:
            lon, lat, s, e = float(r["경도(Y좌표)"]), float(r["위도(X좌표)"]), d(r["start"]), d(r["end"])
        except (ValueError, KeyError):
            continue
        if (e - s).days < MAXRUN:
            events.append([None, s, e, r["공연/행사명"], r["장소"], "서울시 문화행사", 0, lon, lat])
ven = {}
with open(os.path.join(HEAT, "data", "raw", "kopis", "venues.csv"), encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        try:
            ven[r["mt10id"]] = (float(r["lo"]), float(r["la"]), int(float(r["seatscale"] or 0)))
        except ValueError:
            pass
names = {}
with open(os.path.join(HEAT, "data", "raw", "kopis", "performances.csv"), encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        names[r["mt20id"]] = r["prfnm"]
with open(os.path.join(HEAT, "data", "raw", "kopis", "perf_details.csv"), encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        if r["mt10id"] not in ven:
            continue
        try:
            s, e = d(r["prfpdfrom"]), d(r["prfpdto"])
        except ValueError:
            continue
        if (e - s).days < MAXRUN:
            lon, lat, seats = ven[r["mt10id"]]
            events.append([None, s, e, names.get(r["mt20id"], r["mt20id"]), r["fcltynm_detail"], "KOPIS", seats, lon, lat])
cache = {}
for ev in events:
    k = (round(ev[7], 5), round(ev[8], 5))
    if k not in cache:
        cache[k] = dong_of(ev[7], ev[8])
    ev[0] = cache[k]
by_dong = {}
for ev in events:
    if ev[0]:
        by_dong.setdefault(ev[0], []).append(ev)
rows, matched, total = [], 0, 0
with open(os.path.join(HEAT, "reports", "peaks", "spike_events.csv"), encoding="utf-8-sig") as f:
    for p in csv.DictReader(f):
        total += 1
        day = date.fromisoformat(p["date"])
        cands = [ev for ev in by_dong.get(p["dong"], []) if ev[1] <= day <= ev[2]]
        cands.sort(key=lambda ev: ((ev[2] - ev[1]).days, -ev[6]))
        matched += bool(cands)
        for k, ev in enumerate(cands[:3], 1):
            run = (ev[2] - ev[1]).days + 1
            strong = ((ev[5] == "KOPIS" and ev[6] >= BIG_SEATS and run <= 7)
                      or (ev[5] != "KOPIS" and run <= 7 and any(k in ev[3] for k in CROWD)))
            rows.append({"date": p["date"], "dong": p["dong"], "dong_name": p["name"], "rank": k, "source": ev[5], "event": ev[3],
                         "place": ev[4], "start": str(ev[1]), "end": str(ev[2]), "seats": ev[6] or "", "strong": int(strong)})
out = os.path.join(HEAT, "data", "processed", "site", "peak_events.csv")
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"events with a dong: {sum(1 for e in events if e[0])} of {len(events)}; peaks {total}, with a candidate {matched}, "
      f"with a strong candidate {len({(r['date'], r['dong']) for r in rows if r['strong']})}")
for r in [r for r in rows if r["rank"] == 1][:25]:
    print(r["date"], r["dong_name"], "|", r["source"], "|", r["event"][:40], "|", r["place"][:25], r["start"], r["end"])
