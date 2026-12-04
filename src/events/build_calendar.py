"""행사 달력 만들기 (재현, 2026-12-04). 2023-01 ~ 2026-12, 동 × 날짜 단위.

입력
  KOPIS (재현 맥에서 src/events/kopis_fetch_seoul.py로 받음, git 제외): data/raw/kopis_jh/{facilities,halls,performances,details}.csv
    출처: (재)예술경영지원센터 공연예술통합전산망(www.kopis.or.kr)
  KBO 일정 (재현 맥에서 kbo_fetch.py로 받음, git 제외): data/raw/kbo/games_raw.csv
  K리그 일정·관중 (재현 맥에서 kleague_fetch.py로 받음, kleague.com, git 제외): data/raw/kleague/kleague_games.csv
  직접 모은 행사: data/external/events/manual_events.csv (출처 열 있음)
규칙
  - 공연장 좌표 → 행정동(2025-12-31 경계, 팀 단위 코드 = 행안부 코드 앞 8자리, 11230515·11230533 → 11230536)
  - KOPIS 공연: 상세(dtguidance)의 요일 안내로 실제 공연 날을 고른다. 못 읽으면 기간 전체(최대 31일).
    좌석: 상세의 '시설 (공연장)' 이름으로 공연장 좌석을 찾는다. 못 찾으면 그 시설의 가장 큰 공연장 좌석.
    좌석 MIN_SEATS(3,000) 이상 공연만 남긴다.
  - 야구: 구장 '잠실' → 잠실종합운동장 동, '고척' → 고척스카이돔 동. 우천취소 등 비고가 있는 경기는 뺀다.
  - K리그: 서울 구장('서울 월드컵' → 성산2동, '목동 종합' → 목1동). 좌석 대신 실제 관중 수(audienceQty). 2026 미래 경기는 관중이 없어 구장 좌석 66,704/15,000의 1/3로 둔다.
  - 대학 축제: 대학 이름이 들어간 KOPIS 시설 좌표로 동을 찾는다. 없으면 UNIV_DONG 표.
  - announce: 'annual'(매년 같은 시기), 'season'(정규 시즌 일정), 'forecast'(기상청·민간 예보), 'listing'(공연, 발표일 모름), 'sudden'(돌발)
출력: data/processed/events/event_days.csv (date, unit, event, category, seats, shows, announce, registered, source)
  registered = KOPIS 최초 등록일(frstregdt). 2026 시험에서 '예측 시점에 알 수 있던 공연'을 고르는 데 쓴다(등록일 ≤ 예측 시점).
"""
import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path("/home/claude/heat")
KOPIS = ROOT / "data/raw/kopis_jh"
KBO = ROOT / "data/raw/kbo/games_raw.csv"
KLEAGUE = ROOT / "data/raw/kleague/kleague_games.csv"
KL_FIELDS = {"서울 월드컵": ("성산2동", 66704), "목동 종합": ("목1동", 15000)}
MANUAL = ROOT / "data/external/events/manual_events.csv"
OUT = ROOT / "data/processed/events"
MERGE = {"11230515": "11230536", "11230533": "11230536"}
MIN_SEATS = 3000      # 수집도 3,000석 이상 공연장만 상세 조회 (재민 BIG_SEATS와 같음)
MAXRUN = 31
DAYS = {"월": 0, "화": 1, "수": 2, "목": 3, "금": 4, "토": 5, "일": 6}
# 대학 본캠퍼스 → 행정동(팀 단위 코드). 확인 방법: 캠퍼스 안 KOPIS 공연시설 좌표가 들어간 동(서울대·외대·고려대·연세대·한양대·경희대·
# 건국대·숭실대·광운대·세종대·성균관대·서강대), 나머지는 캠퍼스 주소의 행정동(이화여대: 대현동 → 행정동 신촌동). 확실하지 않은 대학(덕성여대)은 넣지 않는다.
UNIV_DONG = {"서울대학교": "11620735", "한국외국어대학교": "11230740", "고려대학교": "11290600", "연세대학교": "11410585",
             "한양대학교": "11200550", "경희대학교": "11230710", "건국대학교": "11215710", "숭실대학교": "11590530",
             "광운대학교": "11350560", "세종대학교": "11215730", "성균관대학교": "11110650", "서강대학교": "11440600",
             "중앙대학교": "11590605", "동국대학교": "11140570", "홍익대학교": "11440660", "서울시립대학교": "11230560",
             "이화여자대학교": "11410585", "한국체육대학교": "11710566"}


def dongs():
    d = gpd.read_parquet(ROOT / "data/external/geo/emd_20251231.parquet")
    d = d[d.sidocd.astype(str) == "11"].set_geometry("geom").to_crs(5179)
    d["unit"] = d.emdcd.astype(str).str[:8].map(lambda c: MERGE.get(c, c))
    return d[["unit", "emdnm", "geom"]]


def to_unit(df, lat, lon, D):
    g = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(pd.to_numeric(df[lon], errors="coerce"), pd.to_numeric(df[lat], errors="coerce")), crs=4326).to_crs(5179)
    j = gpd.sjoin(g, D[["unit", "geom"]], how="left", predicate="within")
    return j["unit"].to_numpy()


def seats(x):
    try:
        return int(str(x).replace(",", "").strip())
    except ValueError:
        return 0


def show_days(start, end, guide):
    days = pd.date_range(start, end, freq="D")
    if len(days) == 0:
        return []
    want = set()
    g = str(guide or "")
    for a, b in re.findall(r"([월화수목금토일])요일\s*~\s*([월화수목금토일])요일", g):
        i, j = DAYS[a], DAYS[b]
        want |= set(range(i, j + 1)) if i <= j else set(range(i, 7)) | set(range(0, j + 1))
    for a in re.findall(r"([월화수목금토일])요일", g):
        want.add(DAYS[a])
    pick = [d for d in days if d.weekday() in want] if want else list(days)
    if not want and len(days) > MAXRUN:
        pick = list(days[:MAXRUN])
    return pick


def kopis(D):
    fac = pd.read_csv(KOPIS / "facilities.csv", dtype=str)
    halls = pd.read_csv(KOPIS / "halls.csv", dtype=str)
    perf = pd.read_csv(KOPIS / "performances.csv", dtype=str)
    det = pd.read_csv(KOPIS / "details.csv", dtype=str)
    fac["unit"] = to_unit(fac, "la", "lo", D)
    halls["seats"] = halls.seatscale.map(seats)
    fmax = halls.groupby("mt10id").seats.max()
    d = det.merge(perf[["mt20id", "prfpdfrom", "prfpdto"]], on="mt20id", how="left", suffixes=("", "_l"))
    d = d.merge(fac[["mt10id", "unit", "fcltynm"]].rename(columns={"fcltynm": "facility"}), on="mt10id", how="left")
    hseat = halls.set_index("mt13id").seats
    rows = []
    for r in d.itertuples():
        s = int(hseat.get(r.mt13id, 0)) if isinstance(r.mt13id, str) else 0      # 상세의 공연장 ID로 좌석
        if s == 0:
            hall = re.search(r"\(([^()]*)\)\s*$", str(r.fcltynm))
            hs = halls[(halls.mt10id == r.mt10id)]
            if hall is not None:
                m = hs[hs.prfplcnm.astype(str).str.replace(" ", "") == hall.group(1).replace(" ", "")]
                s = int(m.seats.max()) if len(m) else 0
        if s == 0:
            s = int(fmax.get(r.mt10id, 0))
        if s < MIN_SEATS or pd.isna(r.unit):
            continue
        st = pd.to_datetime(str(r.prfpdfrom).replace(".", "-"), errors="coerce")
        ed = pd.to_datetime(str(r.prfpdto).replace(".", "-"), errors="coerce")
        if pd.isna(st) or pd.isna(ed):
            continue
        reg = pd.to_datetime(str(r.frstregdt)[:10], errors="coerce")
        for day in show_days(st, ed, r.dtguidance):
            rows.append({"date": day.date(), "unit": r.unit, "event": f"{r.prfnm} @ {r.fcltynm}", "category": f"kopis:{r.genrenm}",
                         "seats": s, "shows": 1, "announce": "listing", "registered": None if pd.isna(reg) else reg.date(),
                         "source": "KOPIS"})
    return pd.DataFrame(rows), fac


def teams(cells):
    m = re.search(r"([A-Za-z가-힣]+)\s*\d*\s*vs\s*\d*\s*([A-Za-z가-힣]+)", cells)
    return f"{m.group(1)}-{m.group(2)}" if m else ""


def kbo(fac):
    if not KBO.exists():
        return pd.DataFrame()
    g = pd.read_csv(KBO, dtype=str)
    venue = {"잠실": fac[fac.fcltynm.str.contains("잠실종합운동장|잠실실내체육관", na=False)].unit.dropna(),
             "고척": fac[fac.fcltynm.str.contains("고척", na=False)].unit.dropna()}
    venue = {k: (v.mode().iloc[0] if len(v) else None) for k, v in venue.items()}
    rows = []
    for r in g.itertuples():
        cells = str(r.cells)
        if any(w in cells for w in ("취소", "연기")):
            continue
        for k, u in venue.items():
            if u and re.search(rf"(^|\|)\s*{k}\s*(\||$)", cells):
                md = re.match(r"(\d{2})\.(\d{2})", str(r.day or ""))
                if md:
                    rows.append({"date": pd.Timestamp(int(r.year), int(md.group(1)), int(md.group(2))).date(), "unit": u,
                                 "event": f"KBO {teams(cells)} @ {k}", "category": "baseball", "seats": 23750 if k == "잠실" else 16000,
                                 "shows": 1, "announce": "season", "source": "KBO"})
    return pd.DataFrame(rows).drop_duplicates()


def kleague(D):
    if not KLEAGUE.exists():
        return pd.DataFrame()
    g = pd.read_csv(KLEAGUE, dtype=str)
    name2unit = D.groupby("emdnm").unit.first()
    rows = []
    for r in g.itertuples():
        f = KL_FIELDS.get(str(r.fieldName).strip())
        if f is None:
            continue
        aud = pd.to_numeric(r.audienceQty, errors="coerce")
        rows.append({"date": pd.to_datetime(str(r.gameDate).replace(".", "-")).date(), "unit": name2unit.get(f[0]),
                     "event": f"{r.league} {r.homeTeamName}-{r.awayTeamName} @ {r.fieldName}", "category": "football",
                     "seats": float(aud) if aud and aud > 0 else f[1] / 3, "shows": 1, "announce": "season", "source": "kleague.com"})
    return pd.DataFrame(rows)


def manual(D, fac):
    m = pd.read_csv(MANUAL, dtype=str)
    name2unit = D.groupby("emdnm").unit.first()
    rows = []
    for r in m.itertuples():
        days = pd.date_range(r.start, r.end, freq="D")
        if r.place_kind == "city":
            units = ["ALL"]
        elif r.place_kind == "dong":
            units = [name2unit.get(n) for n in r.place.split("|")]
        else:
            units = [UNIV_DONG.get(r.place)]
        for u in units:
            if u is None:
                print("  동을 못 찾음:", r.name, r.place)
                continue
            for day in days:
                rows.append({"date": day.date(), "unit": u, "event": r.name, "category": r.category, "seats": np.nan,
                             "shows": 1, "announce": r.announce, "source": r.source})
    return pd.DataFrame(rows)


def holiday_eves():
    """공휴일 전날·연말(달력 규칙, 미리 알 수 있음): 12-24, 12-31, 근로자의 날(05-01)과 그 전날, 평일 공휴일의 전날(전날이 평일·토요일일 때)."""
    from heat_ml.kr_calendar import HOLIDAYS
    hol = set(pd.DatetimeIndex(HOLIDAYS).normalize())
    days = set()
    for y in range(2023, 2027):
        days |= {pd.Timestamp(y, 12, 24), pd.Timestamp(y, 12, 31), pd.Timestamp(y, 4, 30), pd.Timestamp(y, 5, 1)}
    for h in hol:
        e = h - pd.Timedelta(days=1)
        if e not in hol and e.weekday() != 6:
            days.add(e)
    return pd.DataFrame([{"date": d.date(), "unit": "ALL", "event": "공휴일 전날·연말·근로자의 날", "category": "holiday_eve", "seats": np.nan,
                          "shows": 1, "announce": "calendar", "source": "달력 규칙"} for d in sorted(days)])


# 개강(학사 일정 규칙, 미리 알 수 있음): 3월·9월 첫 평일. 기숙사 입주 주말부터 둘째 주까지 = 시작 −3일 ~ +10일
TERM_STARTS = ["2023-03-02", "2023-09-01", "2024-03-04", "2024-09-02", "2025-03-04", "2025-09-01", "2026-03-03", "2026-09-01"]
TERM_EXTRA = {"국민대학교": "11290640", "서울과학기술대학교": "11350600", "명지대학교": "11410700"}


def term_starts():
    units = sorted(set(UNIV_DONG.values()) | set(TERM_EXTRA.values()))
    rows = []
    for s in TERM_STARTS:
        for day in pd.date_range(pd.Timestamp(s) - pd.Timedelta(days=3), pd.Timestamp(s) + pd.Timedelta(days=10)):
            for u in units:
                rows.append({"date": day.date(), "unit": u, "event": f"대학 개강({s})", "category": "univ_term", "seats": np.nan,
                             "shows": 1, "announce": "calendar", "source": "학사 일정 규칙(3·9월 첫 평일)"})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    D = dongs()
    if (KOPIS / "details.csv").exists():
        k, fac = kopis(D)
    else:
        print("  KOPIS 파일 없음: 직접 모은 행사만")
        k, fac = pd.DataFrame(), pd.DataFrame(columns=["mt10id", "fcltynm", "unit", "la", "lo", "seatscale"])
    b = kbo(fac)
    kl = kleague(D)
    m = manual(D, fac)
    ev = pd.concat([k, b, kl, m, holiday_eves(), term_starts()], ignore_index=True)
    ev = ev[(pd.to_datetime(ev.date) >= "2023-01-01") & (pd.to_datetime(ev.date) <= "2026-12-31")]
    ev.sort_values(["date", "unit"]).to_csv(OUT / "event_days.csv", index=False, encoding="utf-8-sig")
    fac[["mt10id", "fcltynm", "unit", "la", "lo", "seatscale"]].to_csv(OUT / "kopis_facility_unit.csv", index=False, encoding="utf-8-sig")
    print(ev.groupby("category").size().sort_values(ascending=False).head(25))
    print("동-날 수:", len(ev), " 동 수:", ev.unit.nunique())


if __name__ == "__main__":
    main()
