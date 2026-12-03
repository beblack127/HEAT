"""V4: 검색어 묶음 -> 행정동 공간 배분 (dasymetric / areal interpolation). 사전 등록 후 추가한 민감도 분석.

기존(V0~V3)은 '동 쪽에서' 이름을 고른다: 동 면적의 10%(동네)·5%(역)·권역 면적 10% 같은 문턱을 넘은 이름만 붙이고,
동 안 칸별 가중 평균을 낸다. 문턱 값에 근거가 약하다.

V4는 '이름 쪽에서' 나눈다. 문턱이 없다.
  1) 이름마다 실제 영역(footprint)을 만든다
     - 동네(법정동 이름) = 그 법정동 경계,  동네(행정동명) = 그 행정동 경계
     - 역 = 가장 가까운 역 영역(보로노이), 한강 건너편 조각은 버림 (1km 원 대신)
     - 권역 = 상권 영역(+50m, 이름표와 같음)
     - 영역은 육지(행정동 − 한강)로 자른다. 묶음 영역 = 묶음 안 이름 영역의 합집합
  2) 묶음의 검색량을 영역 안 '보조 자료' 비율대로 동에 나눈다 (묶음마다 동 비율 합 = 1)
     - 음식(맛집·카페·술집, F): 영역 안 음식점(2023-12-31 영업) 중 그 동에 있는 비율
     - 나들이(데이트·가볼만한곳·핫플, L): 영역 안 상권 면적 중 그 동 비율
     - 영역 안에 음식점(상권)이 없으면 육지 면적 비율
  3) 동 값 = 배분된 묶음 값의 합 -> 서울 비중
  동명이소 4개 묶음: 이름표에서 쓰지 않은 동(usable=0)과, 쓰는 동에서 2km 넘게 떨어진 조각은 뺀다(이름표 규칙과 같음).

입력: build/search_v2/out (build_weights.py 산출: 03_이름표_사전.csv, geo/*.parquet), links_weights.csv
출력: data/processed/search_v2/v4_alloc.csv (keyword_group_id, dong_code8, w_store, w_sk, w_land, n_store, sk_m2, land_m2)
사용: python3 src/search_v2/build_dasymetric.py [build/search_v2/out]
"""
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import MultiPoint
from shapely.ops import unary_union, voronoi_diagram

ROOT = Path(__file__).resolve().parents[2]
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "build/search_v2/out"
GEO = SRC / "geo"
OUT = ROOT / "data/processed/search_v2"
AMB_M = 2000


def main():
    land = gpd.read_parquet(GEO / "land.parquet")[["dong_code8", "geometry"]]
    skland = gpd.read_parquet(GEO / "skland.parquet")[["dong_code8", "geometry"]]
    umd = gpd.read_parquet(GEO / "umd.parquet").dissolve("legal_full").reset_index()[["legal_full", "geometry"]]
    gw = gpd.read_parquet(GEO / "gwon.parquet")
    sta = gpd.read_parquet(GEO / "stations.parquet")
    dongs = gpd.read_parquet(GEO / "dongs.parquet")
    river = gpd.read_parquet(GEO / "river.parquet").geometry.iloc[0]
    stores = gpd.read_parquet(GEO / "stores_20231231.parquet")[["dong_code8", "geometry"]]
    crs = land.crs
    names = pd.read_csv(SRC / "03_이름표_사전.csv", encoding="utf-8-sig")

    # 역 영역: 보로노이(서울 근처 모든 역으로 계산), 한강으로 잘라 역이 있는 쪽만
    seoul = unary_union(dongs.geometry.values)
    env = seoul.envelope.buffer(5000)
    vor = voronoi_diagram(MultiPoint(list(sta.geometry)), envelope=env)
    cells = gpd.GeoDataFrame(geometry=list(vor.geoms), crs=crs)
    cj = gpd.sjoin(gpd.GeoDataFrame(sta[["main"]], geometry=sta.geometry, crs=crs), cells, predicate="within")
    cell_of = {}
    for m, i in zip(cj.main, cj.index_right):
        g = cells.geometry.iloc[i].intersection(seoul).difference(river)
        pt = sta.set_index("main").geometry[m]
        if g.geom_type == "MultiPolygon":
            g = min(g.geoms, key=lambda q: q.distance(pt))
        cell_of[m] = g

    legal = dict(zip(umd.legal_full, umd.geometry))
    adm = dict(zip(dongs.dong_name, dongs.geometry))
    gwon = dict(zip(gw.gwon, gw.geometry))
    foot, miss = [], []
    for r in names.itertuples():
        if r.tier == "동네":
            g = legal.get(r.name, adm.get(r.name))
            how = "법정동" if r.name in legal else "행정동"
        elif r.tier == "역":
            g, how = cell_of.get(r.name), "역 보로노이"
        else:
            g, how = gwon.get(r.name), "권역"
        if g is None or g.is_empty:
            miss.append((r.tier, r.name)); continue
        foot.append({"keyword_group_id": r.keyword_group_id, "tier": r.tier, "name": r.name, "how": how, "geometry": g})
    fp = gpd.GeoDataFrame(foot, crs=crs)
    grp = fp.dissolve("keyword_group_id").reset_index()[["keyword_group_id", "geometry"]]

    # 육지로 자르고 동별 조각
    pieces = gpd.overlay(land, grp, how="intersection", keep_geom_type=True)
    pieces = pieces.dissolve(["keyword_group_id", "dong_code8"]).reset_index()

    # 동명이소: 이름표 usable=0 동 + 쓰는 동에서 2km 넘게 떨어진 조각 제거
    lk = pd.read_csv(OUT / "links_weights.csv", encoding="utf-8-sig", dtype={"dong_code8": str})
    amb = set(lk.loc[lk.usable == 0, "keyword_group_id"])
    dgeom = dongs.set_index("dong_code8").geometry
    keep = np.ones(len(pieces), bool)
    for kg in amb:
        ok = set(lk[(lk.keyword_group_id == kg) & (lk.usable == 1)].dong_code8)
        bad = set(lk[(lk.keyword_group_id == kg) & (lk.usable == 0)].dong_code8)
        okg = unary_union([dgeom[c] for c in ok]) if ok else None
        for i in np.where(pieces.keyword_group_id.eq(kg))[0]:
            c = pieces.dong_code8.iloc[i]
            if c in bad or okg is None or dgeom[c].distance(okg) > AMB_M:
                keep[i] = False
    dropped = pieces.loc[~keep, ["keyword_group_id", "dong_code8"]].values.tolist()
    pieces = pieces[keep].reset_index(drop=True)
    pieces["land_m2"] = pieces.area

    # 보조 자료: 음식점 수, 상권 면적
    j = gpd.sjoin(stores, pieces[["keyword_group_id", "dong_code8", "geometry"]].rename(columns={"dong_code8": "pd"}),
                  predicate="within")
    j = j[j.dong_code8 == j.pd]
    n = j.groupby(["keyword_group_id", "pd"]).size()
    pieces["n_store"] = [int(n.get((k, c), 0)) for k, c in zip(pieces.keyword_group_id, pieces.dong_code8)]
    sko = gpd.overlay(skland, pieces[["keyword_group_id", "dong_code8", "geometry"]].rename(columns={"dong_code8": "pd"}),
                      how="intersection", keep_geom_type=True)
    sko = sko[sko.dong_code8 == sko.pd]
    sa = sko.assign(a=sko.area).groupby(["keyword_group_id", "pd"]).a.sum()
    pieces["sk_m2"] = [float(sa.get((k, c), 0.0)) for k, c in zip(pieces.keyword_group_id, pieces.dong_code8)]

    a = pieces.drop(columns="geometry")
    g = a.groupby("keyword_group_id")
    a["w_land"] = a.land_m2 / g.land_m2.transform("sum")
    tot_s, tot_k = g.n_store.transform("sum"), g.sk_m2.transform("sum")
    a["w_store"] = np.where(tot_s > 0, a.n_store / tot_s.replace(0, np.nan), a.w_land)
    a["w_sk"] = np.where(tot_k > 0, a.sk_m2 / tot_k.replace(0, np.nan), a.w_land)
    a = a[["keyword_group_id", "dong_code8", "w_store", "w_sk", "w_land", "n_store", "sk_m2", "land_m2"]]
    a = a[(a[["w_store", "w_sk", "w_land"]] > 0).any(axis=1)]
    for c in ("w_store", "w_sk", "w_land"):
        a[c] = a[c].round(6)
    a[["sk_m2", "land_m2"]] = a[["sk_m2", "land_m2"]].round(0)
    a.sort_values(["keyword_group_id", "w_store"], ascending=[True, False]).to_csv(OUT / "v4_alloc.csv", index=False, encoding="utf-8-sig")

    # 기존 연결과 비교
    old = lk[lk.usable == 1][["keyword_group_id", "dong_code8"]].drop_duplicates()
    m = a.merge(old.assign(old=1), how="outer", on=["keyword_group_id", "dong_code8"])
    big = m.w_store.fillna(0) >= 0.05
    meta = {"groups": int(a.keyword_group_id.nunique()), "pairs": int(len(a)),
            "names_without_footprint": miss, "ambiguous_groups": sorted(amb), "pieces_dropped_ambiguity": len(dropped),
            "groups_fallback_land_store": int((a.groupby("keyword_group_id").n_store.sum() == 0).sum()),
            "groups_fallback_land_sk": int((a.groupby("keyword_group_id").sk_m2.sum() == 0).sum()),
            "pairs_old_links": int(len(old)),
            "old_links_kept_in_v4": int((m.old.eq(1) & m.w_store.notna()).sum()),
            "new_pairs_w_store>=0.05_not_in_old": int((big & m.old.isna()).sum()),
            "old_links_with_w_store<0.05": int((m.old.eq(1) & (m.w_store.fillna(0) < 0.05)).sum()),
            "station_cell_median_km2": round(float(np.median([g.area for g in cell_of.values()]) / 1e6), 3)}
    json.dump(meta, open(OUT / "v4_alloc_meta.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(meta, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
