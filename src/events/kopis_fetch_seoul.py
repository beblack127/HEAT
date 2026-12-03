"""KOPIS(공연예술통합전산망) 서울 공연 수집 (HEAT 행사 달력용). 파이썬 기본 모듈만 씀.

사용 (맥 터미널):
  cd ~/26-2학기/시계열데이터분석및실습/플젝/kopis
  python3 kopis_fetch.py            # 키를 물어봐요(화면에 안 보여요)
  또는 KOPIS_KEY=발급받은키 python3 kopis_fetch.py
중간에 멈추거나 하루 호출 한도에 걸리면 같은 명령을 다시 실행하세요. 받은 것은 건너뛰어요(cache 폴더).
결과: facilities.csv, halls.csv, performances.csv, details.csv  (키는 어디에도 저장하지 않아요)
"""
import csv
import getpass
import json
import os
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import date

BASE = "http://www.kopis.or.kr/openApi/restful"
SEOUL = "11"
START, END = (2023, 1), (2026, 12)
MIN_SEATS = 3000          # 이 좌석 수 이상 공연장의 공연만 상세 조회 (동 방문을 움직일 만한 규모, 재민 기준과 같음)
ROWS = 100
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache")
os.makedirs(CACHE, exist_ok=True)
KEY = os.environ.get("KOPIS_KEY") or getpass.getpass("KOPIS 서비스 키: ").strip()
CALLS = 0


def get(path, cache_name, **params):
    """XML 응답을 cache에 저장하고 루트를 돌려줘요. 에러 응답이면 멈춰요."""
    global CALLS
    f = os.path.join(CACHE, cache_name + ".xml")
    if os.path.exists(f):
        return ET.parse(f).getroot()
    q = urllib.parse.urlencode({"service": KEY, **params})
    url = f"{BASE}/{path}?{q}"
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; HEAT-research-client)"})
            with urllib.request.urlopen(req, timeout=30) as r:   # 파이썬 기본 이름은 KOPIS가 거부(400, 재민 확인)
                body = r.read()
            break
        except Exception as e:
            time.sleep(2 * (attempt + 1))
            if attempt == 4:
                sys.exit(f"[중단] 접속 실패 ({path}): {type(e).__name__}. 다시 실행하면 이어서 받아요.")
    CALLS += 1
    root = ET.fromstring(body)
    txt = body.decode("utf-8", "ignore")
    if "returncode" in txt and "<db>" not in txt:
        sys.exit("[중단] KOPIS 응답 오류(키 확인 또는 하루 호출 한도). 받은 것은 저장돼 있어요. 응답 앞부분: " + txt[:200].replace(KEY, "***"))
    with open(f, "wb") as w:
        w.write(body)
    time.sleep(0.1)
    return root


def rows(root):
    return [{c.tag: (c.text or "").strip() for c in db if len(c) == 0} for db in root.findall("db")]


def write(name, recs):
    if not recs:
        return
    keys = sorted({k for r in recs for k in r})
    with open(os.path.join(HERE, name), "w", newline="", encoding="utf-8-sig") as w:
        wr = csv.DictWriter(w, fieldnames=keys)
        wr.writeheader(); wr.writerows(recs)
    print(f"  {name}: {len(recs)}줄")


def months():
    y, m = START
    while (y, m) <= END:
        last = (date(y + (m == 12), m % 12 + 1, 1) - date.resolution).day
        yield f"{y}{m:02d}01", f"{y}{m:02d}{last:02d}", f"{y}{m:02d}"
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def main():
    # 1) 서울 공연시설 목록 + 상세(좌석 수, 좌표, 공연장별 좌석)
    print("1/3 공연시설")
    fac, page = [], 1
    while True:
        r = rows(get("prfplc", f"prfplc_p{page}", cpage=page, rows=ROWS, signgucode=SEOUL))
        if not r:
            break
        fac += r; page += 1
    facilities, halls = [], []
    for i, f in enumerate(fac):
        root = get(f"prfplc/{f['mt10id']}", f"prfplc_{f['mt10id']}")
        d = rows(root)[0] if rows(root) else {}
        facilities.append({**f, **d})
        for h in root.iter("mt13"):
            halls.append({"mt10id": f["mt10id"], "fcltynm": f.get("fcltynm", ""), **{c.tag: (c.text or "").strip() for c in h}})
        if i % 100 == 0:
            print(f"  시설 {i}/{len(fac)} (호출 {CALLS})")
    write("facilities.csv", facilities); write("halls.csv", halls)

    # 2) 월별 서울 공연 목록
    print("2/3 공연 목록 (월별)")
    perf = []
    for st, ed, tag in months():
        page = 1
        while True:
            r = rows(get("pblprfr", f"pblprfr_{tag}_p{page}", stdate=st, eddate=ed, cpage=page, rows=ROWS, signgucode=SEOUL))
            if not r:
                break
            perf += r; page += 1
        print(f"  {tag}: 누적 {len(perf)} (호출 {CALLS})")
    uniq = {p["mt20id"]: p for p in perf}
    write("performances.csv", list(uniq.values()))

    # 3) 큰 공연장 공연만 상세 (실제 회차 안내 dtguidance, 시설 ID)
    print(f"3/3 공연 상세 (좌석 {MIN_SEATS} 이상 공연장)")
    def seats(x):
        try:
            return int(str(x).replace(",", ""))
        except ValueError:
            return 0
    big = {h["fcltynm"] for h in halls if seats(h.get("seatscale")) >= MIN_SEATS}
    targets = [p for p in uniq.values() if any(p.get("fcltynm", "").startswith(n) for n in big)]
    print(f"  대상 {len(targets)}개")
    det = []
    for i, p in enumerate(targets):
        r = rows(get(f"pblprfr/{p['mt20id']}", f"detail_{p['mt20id']}"))
        if r:
            det.append({k: v for k, v in r[0].items() if k not in ("poster", "sty")})
        if i % 200 == 0:
            print(f"  상세 {i}/{len(targets)} (호출 {CALLS})")
    write("details.csv", det)
    print(f"끝. 이번 실행 호출 {CALLS}회. 이 폴더의 csv 4개를 Claude에게 알려주세요.")


if __name__ == "__main__":
    main()
