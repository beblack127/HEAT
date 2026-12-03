"""빈 주 채우기 입력 (재현, 2026-12-04): 공개 달력 + 지하철 하차 동·주 표.

공개 달력 (예측 시점 o = 일요일):
  생활이동  월 파일이 다음 달 10일에 공개된다고 본다(실제 5~9일, OA-22298 파일 목록 2026-12-03 확인).
            o에 공개된 마지막 달의 말일까지가 알려진 날. 7일이 다 알려진 주(일요일 ≤ 그 말일)까지만 '아는 주'로 쓴다.
  지하철    매일 갱신, 3일 전까지 (OA-12914 '데이터 적재는 매일 3일전 데이터를 갱신'). o − 3일(목요일)까지.
  개업      신고 지연 규칙 5주 (CLAUDE.md).  검색  1주.
지하철: 역 이름 → stations.csv 좌표 → 행정동(2025-12-31 경계). 역이 없는 동은 동 경계 1km 안 역의 합(near1km).
  주(월~일) 일평균 하차: 7일 전체(alight_7d), 월~목(alight_mt, 마지막 빈 주는 목요일까지만 알 수 있어서).
출력: data/processed/gapfill/release_calendar.csv, subway_station_dong.csv, subway_weekly.csv.gz
사용: python3 src/gapfill/build_inputs.py
"""
import re

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = "/home/claude/heat"
OUT = f"{ROOT}/data/processed/gapfill"
MERGE = {"11230515": "11230536", "11230533": "11230536"}
MOB_RELEASE_DAY = 10
SUBWAY_LAG_DAYS = 3
OPEN_LAG_WEEKS = 5
SEARCH_LAG_WEEKS = 1
NEAR_M = 1000
ALIAS = {"당고개": "불암산", "자양": "뚝섬유원지"}   # 역 이름 바뀜(지하철 자료는 옛·새 이름이 섞여 있음)


def norm(x):
    x = re.sub(r"\(.*?\)", "", str(x)).replace(" ", "").strip()
    x = x if x == "서울역" else x.rstrip("역")
    return ALIAS.get(x, x)


def mob_last_day(o):
    m = (o - pd.Timedelta(days=MOB_RELEASE_DAY - 1)).to_period("M") - 1
    return m.to_timestamp(how="end").normalize()


def calendar(weeks):
    rows = []
    for o in weeks:
        md = mob_last_day(o)
        mw = md - pd.Timedelta(days=(md.weekday() + 1) % 7)          # 그 날 이전(포함) 마지막 일요일
        rows.append({"origin": o.date(), "mobility_last_day": md.date(), "mobility_last_week": mw.date(),
                     "mobility_gap_weeks": int((o - mw).days // 7), "subway_last_day": (o - pd.Timedelta(days=SUBWAY_LAG_DAYS)).date(),
                     "opens_last_week": (o - pd.Timedelta(weeks=OPEN_LAG_WEEKS)).date(),
                     "search_last_week": (o - pd.Timedelta(weeks=SEARCH_LAG_WEEKS)).date()})
    return pd.DataFrame(rows)


def main():
    weeks = pd.date_range("2023-01-08", "2025-12-28", freq="7D")
    cal = calendar(weeks)
    cal.to_csv(f"{OUT}/release_calendar.csv", index=False)
    print("생활이동 빈 주 수:", cal.mobility_gap_weeks.value_counts().sort_index().to_dict())

    st = pd.read_csv(f"{ROOT}/data/external/geo/stations.csv", encoding="cp949")
    st["key"] = st.역사명.map(norm)
    st = st.drop_duplicates("key")
    sg = gpd.GeoDataFrame(st, geometry=gpd.points_from_xy(st.경도, st.위도), crs=4326).to_crs(5179)
    d = gpd.read_parquet(f"{ROOT}/data/external/geo/emd_20251231.parquet")
    d = d[d.sidocd.astype(str) == "11"].set_geometry("geom").to_crs(5179)
    d["dong_code8"] = d.emdcd.astype(str).str[:8]          # 행안부 코드 앞 8자리 = 팀 패널 단위 코드
    d["unit"] = d.dong_code8.astype(str).map(lambda c: MERGE.get(c, c))
    own = gpd.sjoin(sg, d[["unit", "geom"]], predicate="within")[["key", "unit"]].assign(kind="own")
    has = set(own.unit)
    rest = d[~d.unit.isin(has)].copy()
    rest["geom"] = rest.geom.buffer(NEAR_M)
    near = gpd.sjoin(sg, rest[["unit", "geom"]].set_geometry("geom"), predicate="within")[["key", "unit"]].assign(kind="near1km")
    mp = pd.concat([own, near], ignore_index=True)

    sub = pd.read_parquet(f"{ROOT}/data/raw/subway/subway_daily.parquet")
    sub["key"] = sub.station.map(norm)
    sub = sub.groupby(["key", "date"], as_index=False).alight.sum()
    unmatched = sorted(set(sub.key) - set(st.key))
    j = sub.merge(mp, on="key")
    daily = j.groupby(["unit", "date"]).alight.sum().reset_index()
    daily["week_end"] = daily.date + pd.to_timedelta((6 - daily.date.dt.weekday) % 7, unit="D")
    daily["mt"] = daily.date.dt.weekday <= 3
    w7 = daily.groupby(["week_end", "unit"]).agg(alight_7d=("alight", "mean"), days=("alight", "size"))
    wmt = daily[daily.mt].groupby(["week_end", "unit"]).alight.mean().rename("alight_mt")
    w = w7.join(wmt).reset_index()
    w = w[w.days == 7].drop(columns="days")
    w = w.merge(mp.groupby("unit").kind.first().rename("kind"), on="unit")
    w.to_csv(f"{OUT}/subway_weekly.csv.gz", index=False)
    mp.to_csv(f"{OUT}/subway_station_dong.csv", index=False, encoding="utf-8-sig")
    n_units = d.unit.nunique()
    print(f"역 매칭 안 됨 {len(unmatched)}개: {unmatched}")
    print(f"동 {n_units}개 중 역 있음 {len(has)}, 1km 안 역 {near.unit.nunique()}, 없음 {n_units - len(has) - near.unit.nunique()}")
    print("지하철 주 범위:", w.week_end.min().date(), w.week_end.max().date())


if __name__ == "__main__":
    main()
