"""Download Seoul performances and venues from the KOPIS Open API.
출처: (재)예술경영지원센터 공연예술통합전산망(www.kopis.or.kr)

Needs KOPIS_KEY in HEAT/.env (never printed). Writes to data/raw/kopis/ (git-ignored):
  performances.csv  performance list for Seoul (signgucode 11), queried month by month 2023-01 .. 2025-08
  venues.csv        Seoul venue list + detail (coordinates, seats, halls)
Usage: python src/events/fetch_kopis.py
"""
import csv, os, re, sys, time
import urllib.request, urllib.parse
import xml.etree.ElementTree as ET
from datetime import date, timedelta

HEAT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(HEAT, "data", "raw", "kopis")
os.makedirs(OUT, exist_ok=True)
KEY = None
for line in open(os.path.join(HEAT, ".env"), encoding="utf-8"):
    m = re.match(r"\s*KOPIS_KEY\s*=\s*\"?([^\"\s]+)", line)
    if m:
        KEY = m.group(1)
if not KEY:
    sys.exit("KOPIS_KEY missing in .env")
BASE = "http://kopis.or.kr/openApi/restful/"
UA = "Mozilla/5.0 (compatible; HEAT-research-client)"   # the default Python agent is refused (400)


def get(path, **params):
    q = urllib.parse.urlencode({"service": KEY, **params})
    for attempt in range(4):
        try:
            req = urllib.request.Request(BASE + path + "?" + q, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=30) as r:
                root = ET.fromstring(r.read())
            time.sleep(0.15)
            return [{c.tag: (c.text or "").strip() for c in db} for db in root.findall("db")], root
        except Exception as e:  # do not print the URL (contains the key)
            print(f"  retry {attempt + 1} for {path} {params.get('stdate', '')} page {params.get('cpage', '')}: {type(e).__name__}")
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"failed: {path} {params}")


# ---------- optional: details (hall name) for performances at venues with a hall of >= 5,000 seats ----------
# The list API gives only the venue name ("올림픽공원"); the detail gives "시설명 (공연장명)".
# Usage: python src/events/fetch_kopis.py details   (after the main run) -> perf_details.csv
if len(sys.argv) > 1 and sys.argv[1] == "details":
    big = set()
    for v in csv.DictReader(open(os.path.join(OUT, "venues.csv"), encoding="utf-8")):
        seats = [int(h.rsplit(":", 1)[1].replace(",", "")) for h in v["halls"].split(" | ") if ":" in h and h.rsplit(":", 1)[1].replace(",", "").strip().isdigit()]
        if seats and max(seats) >= 5000:
            big.add(v["fcltynm"].strip())
    todo = [r for r in csv.DictReader(open(os.path.join(OUT, "performances.csv"), encoding="utf-8")) if r["fcltynm"].strip() in big]
    print("venues with a big hall", len(big), "performances to detail", len(todo), flush=True)
    det = []
    for i, r in enumerate(todo):
        rows, _ = get("pblprfr/" + r["mt20id"])
        d = rows[0] if rows else {}
        det.append({"mt20id": r["mt20id"], "fcltynm_detail": d.get("fcltynm", ""), "mt10id": d.get("mt10id", ""),
                    "prfpdfrom": d.get("prfpdfrom", ""), "prfpdto": d.get("prfpdto", ""), "dtguidance": d.get("dtguidance", "")})
        if (i + 1) % 100 == 0:
            print("details", i + 1, flush=True)
    with open(os.path.join(OUT, "perf_details.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(det[0])); w.writeheader(); w.writerows(det)
    sys.exit(0)

# ---------- performances, month by month ----------
perf, seen = [], set()
m0 = date(2023, 1, 1)
while m0 <= date(2025, 8, 1):
    m1 = (m0.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1)
    page, got = 1, 0
    while True:
        rows, _ = get("pblprfr", stdate=m0.strftime("%Y%m%d"), eddate=m1.strftime("%Y%m%d"), cpage=page, rows=100, signgucode=11)
        for r in rows:
            if r.get("mt20id") and r["mt20id"] not in seen:
                seen.add(r["mt20id"]); perf.append(r)
        got += len(rows)
        if len(rows) < 100:
            break
        page += 1
    print(m0.strftime("%Y-%m"), "rows", got, "unique so far", len(perf), flush=True)
    m0 = m1 + timedelta(days=1)
cols = ["mt20id", "prfnm", "prfpdfrom", "prfpdto", "fcltynm", "area", "genrenm", "openrun", "prfstate"]
with open(os.path.join(OUT, "performances.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(perf)

# ---------- venues ----------
ven, page = [], 1
while True:
    rows, _ = get("prfplc", cpage=page, rows=100, signgucode=11)
    ven += rows
    if len(rows) < 100:
        break
    page += 1
print("venues listed", len(ven), flush=True)
out = []
for i, v in enumerate(ven):
    _, root = get("prfplc/" + v["mt10id"])
    db = root.find("db")
    d = {c.tag: (c.text or "").strip() for c in db} if db is not None else {}
    halls = db.find("mt13s") if db is not None else None
    hall_list = [] if halls is None else [(h.findtext("prfplcnm") or "").strip() + ":" + (h.findtext("seatscale") or "").strip() for h in halls]
    out.append({"mt10id": v["mt10id"], "fcltynm": d.get("fcltynm", v.get("fcltynm", "")), "seatscale": d.get("seatscale", ""),
                "mt13cnt": d.get("mt13cnt", ""), "la": d.get("la", ""), "lo": d.get("lo", ""), "adres": d.get("adres", ""),
                "fcltychartr": d.get("fcltychartr", v.get("fcltychartr", "")), "halls": " | ".join(hall_list)})
    if (i + 1) % 100 == 0:
        print("venue details", i + 1, flush=True)
with open(os.path.join(OUT, "venues.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
print("done: performances", len(perf), "venues", len(out))
