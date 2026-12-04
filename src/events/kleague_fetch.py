"""K리그 1·2 경기 일정 2023~2026 (상암 등 구장 포함). 맥 기본 curl로 kleague.com에 요청해요.
사용: cd ~/26-2학기/시계열데이터분석및실습/플젝/sports && python3 kleague_fetch.py
결과: kleague_raw/ 월별 원본, kleague_games.csv. 오류는 kleague_log.txt
"""
import csv, json, os, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__)); RAW = os.path.join(HERE, "kleague_raw"); os.makedirs(RAW, exist_ok=True)
URL = "https://www.kleague.com/getScheduleList.do"
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/120 Safari/537.36"

def log(msg):
    with open(os.path.join(HERE, "kleague_log.txt"), "a", encoding="utf-8") as f:
        f.write(f"{time.ctime()} {msg}\n")

def fetch(y, m, league):
    f = os.path.join(RAW, f"k{league}_{y}{m:02d}.json")
    if os.path.exists(f):
        return json.load(open(f, encoding="utf-8"))
    body = json.dumps({"year": str(y), "month": f"{m:02d}", "leagueId": str(league)})
    for a in range(3):
        out = subprocess.run(["curl", "-sS", "--max-time", "30", "-X", "POST", URL, "-A", UA,
                              "-H", "Content-Type: application/json; charset=UTF-8", "-H", "Referer: https://www.kleague.com/schedule.do",
                              "-H", "X-Requested-With: XMLHttpRequest", "--data", body, "-w", "\n%{http_code}"], capture_output=True, text=True)
        text, _, code = out.stdout.rpartition("\n")
        if out.returncode == 0 and code == "200":
            try:
                js = json.loads(text)
                json.dump(js, open(f, "w", encoding="utf-8"), ensure_ascii=False); time.sleep(0.3); return js
            except Exception as e:
                log(f"{y}-{m:02d} K{league} JSON 아님: {text[:300]}")
        else:
            log(f"{y}-{m:02d} K{league} 시도{a+1}: curl {out.returncode} http {code} {out.stderr.strip()[:150]} {text[:200]}")
        time.sleep(2 * (a + 1))
    return None

def main():
    rows = []
    for league in (1, 2):
        for y in (2023, 2024, 2025, 2026):
            for m in range(2, 13):
                js = fetch(y, m, league)
                if js is None:
                    print(f"K{league} {y}-{m:02d} 실패 (kleague_log.txt 참고)"); continue
                data = js.get("data", js)
                games = data.get("scheduleList", []) if isinstance(data, dict) else []
                for g in games:
                    rows.append({"league": f"K{league}", **{k: g.get(k) for k in ("gameDate", "gameTime", "homeTeamName", "awayTeamName", "fieldName", "fieldNameFull", "audienceQty", "endYn")}})
            print(f"K{league} {y}: 누적 {len(rows)}")
    if rows:
        with open(os.path.join(HERE, "kleague_games.csv"), "w", newline="", encoding="utf-8-sig") as w:
            wr = csv.DictWriter(w, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    print(f"끝. kleague_games.csv {len(rows)}줄")

if __name__ == "__main__":
    main()
