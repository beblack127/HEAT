"""KBO 경기 일정(구장 포함) 수집 2023~2026 (HEAT 행사 달력: 잠실·고척 야구 경기). 파이썬 기본 모듈만 씀.

사용 (맥 터미널):  cd ~/26-2학기/시계열데이터분석및실습/플젝/kbo && python3 kbo_fetch.py
결과: raw/ 폴더에 월별 원본 JSON, games.csv (날짜, 시간, 원정, 홈, 구장, 비고)
중간에 멈추면 다시 실행하면 이어서 받아요.
"""
import csv
import json
import os
import re
import time
import urllib.parse
import urllib.request
import subprocess

URL = "https://www.koreabaseball.com/ws/Schedule.asmx/GetScheduleList"
HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")
os.makedirs(RAW, exist_ok=True)
HDR = {"User-Agent": "Mozilla/5.0 (Macintosh) HEAT-research", "Referer": "https://www.koreabaseball.com/Schedule/Schedule.aspx",
       "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8", "X-Requested-With": "XMLHttpRequest"}
SERIES = "0,1,3,4,5,7,9"      # 정규·시범·포스트시즌 전부


def fetch(year, month):
    f = os.path.join(RAW, f"{year}{month:02d}.json")
    if os.path.exists(f):
        return json.load(open(f, encoding="utf-8"))
    data = urllib.parse.urlencode({"leId": 1, "srIdList": SERIES, "seasonId": year, "gameMonth": f"{month:02d}", "teamId": ""}).encode()
    for a in range(4):
        try:
            # 맥 python3는 https 인증서가 없어 실패(URLError)해서, 맥 기본 curl로 POST 해요
            cmd = ["curl", "-sS", "--fail", "--max-time", "30", "-X", "POST", URL, "--data", data.decode()]
            for k, v in HDR.items():
                cmd += ["-H", f"{k}: {v}"]
            out = subprocess.run(cmd, capture_output=True, text=True)
            if out.returncode != 0:
                raise RuntimeError(f"curl {out.returncode}: {out.stderr.strip()[:200]}")
            js = json.loads(out.stdout)
            json.dump(js, open(f, "w", encoding="utf-8"), ensure_ascii=False)
            time.sleep(0.5)
            return js
        except Exception as e:
            print(f"  재시도 {year}-{month:02d}: {type(e).__name__} {e}")
            with open(os.path.join(HERE, "log.txt"), "a", encoding="utf-8") as lg:
                lg.write(f"{time.ctime()} {year}-{month:02d} {type(e).__name__} {e}\n")
            time.sleep(3 * (a + 1))
    raise SystemExit(f"[중단] {year}-{month:02d} 실패. 다시 실행하면 이어서 받아요.")


def text(cell):
    return re.sub(r"<[^>]+>", " ", cell.get("Text", "")).strip()


def main():
    out = []
    for y in (2023, 2024, 2025, 2026):
        for m in range(3, 12):
            js = fetch(y, m)
            day = None
            for row in js.get("rows", []):
                cells = row.get("row", [])
                vals = [text(c) for c in cells]
                cls = [c.get("Class", "") for c in cells]
                if "day" in cls:
                    day = vals[cls.index("day")]
                rec = {"year": y, "day": day, "cells": " | ".join(vals)}
                out.append(rec)
            print(f"{y}-{m:02d}: 누적 {len(out)}줄")
    with open(os.path.join(HERE, "games_raw.csv"), "w", newline="", encoding="utf-8-sig") as w:
        wr = csv.DictWriter(w, fieldnames=["year", "day", "cells"]); wr.writeheader(); wr.writerows(out)
    print("끝. games_raw.csv와 raw 폴더를 Claude에게 알려주세요.")


if __name__ == "__main__":
    main()
