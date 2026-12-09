"""실험 4 원인 유형 계산 (docs/experiments/type_routing_plan.md §2, §8). 2026-12-09 재현.

python -m src.gt_types.cause_types

생활이동은 읽지 않는다. 쓰는 자료:
  행사 달력 data/processed/events/event_days.csv (시설 좌석)
  이름표 data/processed/nametags/01·05·06, _mapdata.json (경계·면적·랜드마크 대신 좌표)
  지도 data/external/geo/landmarks.json (공원)
  지하철 data/raw/subway/subway_daily.parquet (2023년 하차)
  개폐업 data/processed/fnb/행정동_개폐업_월별.csv (영업 점포, 신고 지연 5주 규칙)
출력 data/processed/types/
  cause_flags.csv           unit별 각 기준 값과 해당 여부(고정 유형 C1~C6)
  cause_types_by_origin.csv origin, unit, ctype (C7 신흥 변화형이 시점마다 바뀜)
  cause_types_summary.json  유형별 동 수, 시점 간 바뀌는 비율
우선순위: C1 행사장 > C2 한강·공원 > C3 대학가 > C7 신흥 변화 > C4 업무지구 > C5 관광·도심 > C6 발달상권 > C8 주거
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.events.build_calendar import TERM_EXTRA, UNIV_DONG

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/processed/types"
CITY_HALL = (37.5665, 126.9780)
TH = dict(venue_seats=10000, river_land_gap=0.20, office_top=0.15, center_km=2.0, developed_top=0.15,
          growth_top=0.10, growth_min_stores=30, fnb_lag_days=35, small_type=30)
ORDER = ["C1", "C2", "C3", "C7", "C4", "C5", "C6", "C8"]
NAMES = {"C1": "행사장형", "C2": "한강·공원형", "C3": "대학가형", "C4": "업무지구형", "C5": "관광·도심형",
         "C6": "발달상권형", "C7": "신흥 변화형", "C8": "주거형"}


def km(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = np.sin((lat2 - lat1) * p / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(a))


def point_in_poly(lon, lat, rings):
    inside = False
    ring = rings[0]
    j = len(ring) - 1
    for i in range(len(ring)):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        if (yi > lat) != (yj > lat) and lon < (xj - xi) * (lat - yi) / (yj - yi + 1e-15) + xi:
            inside = not inside
        j = i
    return inside


def static_flags(units):
    dong = pd.read_csv(ROOT / "data/processed/nametags/01_행정동_목록.csv", dtype={"dong_code8": str}, encoding="utf-8-sig")
    dong = dong.set_index("dong_code8").reindex(units)
    f = pd.DataFrame(index=pd.Index(units, name="unit"))
    f["dong_name"] = dong.dong_name

    ev = pd.read_csv(ROOT / "data/processed/events/event_days.csv", dtype={"unit": str}, encoding="utf-8-sig")
    big = ev.loc[ev.unit.ne("ALL") & ev.category.isin(["baseball", "football"]) |
                 (ev.category.str.startswith("kopis") & ev.seats.astype(float).ge(TH["venue_seats"]))]
    f["venue_max_seats"] = big.groupby("unit").seats.apply(lambda s: s.astype(float).max()).reindex(units)
    f["C1"] = f.venue_max_seats.ge(TH["venue_seats"])

    f["river_gap"] = ((dong.area_km2 - dong.land_km2) / dong.area_km2).fillna(0)
    md = json.load(open(ROOT / "data/processed/nametags/_mapdata.json", encoding="utf-8"))
    geo = {ft["properties"]["dong_code8"]: ft["geometry"] for ft in md["dongs"]["features"]}
    parks = [x for x in json.load(open(ROOT / "data/external/geo/landmarks.json", encoding="utf-8")) if x["kind"] == "공원"]
    park_of = {}
    for p in parks:
        for u, g in geo.items():
            polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
            if any(point_in_poly(p["lon"], p["lat"], poly) for poly in polys):
                park_of.setdefault(u, []).append(p["name"])
    f["park"] = pd.Series({u: ", ".join(v) for u, v in park_of.items()}).reindex(units)
    f["C2"] = f.river_gap.ge(TH["river_land_gap"]) | f.park.notna()

    univ = set(UNIV_DONG.values()) | set(TERM_EXTRA.values())
    f["C3"] = f.index.isin(univ)

    st = pd.read_csv(ROOT / "data/processed/nametags/05_행정동_역_연결표.csv", dtype={"dong_code8": str}, encoding="utf-8-sig")
    st = st.loc[st.dist_to_dong_m.astype(float).eq(0), ["dong_code8", "station"]].drop_duplicates()
    sub = pd.read_parquet(ROOT / "data/raw/subway/subway_daily.parquet")
    sub = sub.loc[sub.date.dt.year.eq(2023)]
    sub["wkend"] = sub.date.dt.weekday >= 5
    daily = sub.groupby(["station", "wkend"]).alight.mean().unstack()
    m = st.merge(daily, left_on="station", right_index=True)
    agg = m.groupby("dong_code8")[[False, True]].sum()
    f["office_ratio"] = (agg[False] / agg[True]).reindex(units)
    cut = f.office_ratio.quantile(1 - TH["office_top"])
    f["C4"] = f.office_ratio.ge(cut)                         # 역이 없는 동은 NaN → False (다음 규칙으로)

    sk = pd.read_csv(ROOT / "data/processed/nametags/06_행정동_상권_연결표.csv", dtype={"dong_code8": str}, encoding="utf-8-sig")
    tour = set(sk.loc[sk.sangkwon_type.eq("관광특구"), "dong_code8"])
    f["center_km"] = km(dong.lat, dong.lon, *CITY_HALL)
    f["C5"] = f.index.isin(tour) | f.center_km.le(TH["center_km"])
    dev = sk.loc[sk.sangkwon_type.eq("발달상권")].groupby("dong_code8").overlap_m2.apply(lambda s: s.astype(float).sum())
    f["developed_share"] = (dev.reindex(units).fillna(0) / (dong.land_km2 * 1e6)).fillna(0)
    f["C6"] = f.developed_share.ge(f.developed_share.quantile(1 - TH["developed_top"])) & f.developed_share.gt(0)
    return f


def growth_by_origin(units, origins):
    fnb = pd.read_csv(ROOT / "data/processed/fnb/행정동_개폐업_월별.csv", dtype={"code": str}, encoding="utf-8-sig")
    fnb = fnb.loc[fnb.level.eq("dong")]
    w = fnb.pivot_table(index="month", columns="code", values="영업점포", aggfunc="sum")
    w.index = pd.PeriodIndex(w.index, freq="M")
    rows = []
    for o in origins:
        last = (o - pd.Timedelta(days=TH["fnb_lag_days"])).to_period("M") - 1   # 그 달이 끝난 뒤 5주가 지난 달까지
        if last - 12 not in w.index or last not in w.index:
            continue
        base, now = w.loc[last - 12], w.loc[last]
        g = (now / base - 1).where(base >= TH["growth_min_stores"]).reindex(units)
        top = g.ge(g.quantile(1 - TH["growth_top"]))
        rows.append(pd.DataFrame({"origin": o, "unit": units, "fnb_month": str(last), "growth": g.to_numpy(), "C7": top.to_numpy()}))
    return pd.concat(rows, ignore_index=True)


def main():
    units = pd.read_csv(ROOT / "data/processed/types/dong_types.csv", dtype={"unit": str}).unit.tolist()
    from heat_ml.common.run_ridge import origin_dates
    origins = sorted(set(origin_dates("masked13")) | set(origin_dates("pool40"))
                     | set(pd.date_range("2026-01-04", "2026-07-26", freq="W-SUN")))
    f = static_flags(units)
    g = growth_by_origin(units, origins)
    t = g.merge(f[["C1", "C2", "C3", "C4", "C5", "C6"]], left_on="unit", right_index=True)
    t["ctype"] = "C8"
    for c in reversed(ORDER[:-1]):
        t.loc[t[c].astype(bool), "ctype"] = c
    t[["origin", "unit", "ctype", "growth", "fnb_month"]].to_csv(OUT / "cause_types_by_origin.csv", index=False)
    f.to_csv(OUT / "cause_flags.csv", encoding="utf-8-sig")

    ev = t.loc[t.origin.lt("2026-01-01")]
    counts = ev.groupby(["origin", "ctype"]).size().unstack(fill_value=0)
    piv = ev.pivot(index="unit", columns="origin", values="ctype")
    switch = float((piv.ne(piv.shift(axis=1)) & piv.shift(axis=1).notna()).sum().sum() / (piv.shape[0] * (piv.shape[1] - 1)))
    static = f.assign(t=None)
    summary = {
        "thresholds": TH, "order": [f"{c} {NAMES[c]}" for c in ORDER],
        "flag_counts_before_priority": {NAMES[c]: int(f[c].sum()) for c in ["C1", "C2", "C3", "C4", "C5", "C6"]},
        "type_counts_2025_origins_median": {NAMES[c]: int(counts[c].median()) if c in counts else 0 for c in ORDER},
        "type_counts_range": {NAMES[c]: [int(counts[c].min()), int(counts[c].max())] for c in ORDER if c in counts},
        "c7_dongs_ever_2024_2025": int(ev.loc[ev.ctype.eq("C7"), "unit"].nunique()),
        "week_to_week_type_switch_share": round(switch, 4),
        "origins_2025_and_before": int(ev.origin.nunique()), "origins_2026": int(t.origin.ge("2026-01-01").sum() // len(units)),
    }
    (OUT / "cause_types_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str))
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=str))
    names = f.dong_name
    for c in ["C1", "C2", "C3", "C4", "C5", "C6"]:
        print(NAMES[c], ":", ", ".join(names[f[c]].dropna().head(14)))


if __name__ == "__main__":
    main()
