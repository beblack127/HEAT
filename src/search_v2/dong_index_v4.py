"""V4 동 지수 (사전 등록 후 추가한 민감도 분석). build_dasymetric.py의 v4_alloc.csv 사용.

동 값 = Σ_묶음 (묶음 검색 지수 × 묶음→동 배분 비율) -> 서울 비중. 품질 제외는 dong_index.py와 같다.
  V4   음식 묶음(F)은 음식점 비율, 나들이 묶음(L)은 상권 면적 비율로 배분 -> 두 서울 비중 평균 (V2b와 같은 검색 자료)
  V4m  V0 검색 자료(의도 합친 묶음)를 음식점 비율로 배분
  V4a  V0 검색 자료를 육지 면적 비율로 배분 (보조 자료 없는 기본 면적 배분, 비교용)
사용: python3 src/search_v2/dong_index_v4.py
"""
import json

import pandas as pd

from dong_index import GROUPS2, OUT, QUAL, RAW0, RAW2, load_series, to_units_share, weekly_quality


def allocate(piv, alloc, wcol, suffix=""):
    A = alloc.assign(keyword_group_id=alloc.keyword_group_id + suffix)
    A = A[A.keyword_group_id.isin(piv.columns) & (A[wcol] > 0)]
    W = A.pivot_table(index="keyword_group_id", columns="dong_code8", values=wcol, fill_value=0.0)
    return piv[W.index].fillna(0.0) @ W


def main():
    alloc = pd.read_csv(OUT / "v4_alloc.csv", encoding="utf-8-sig", dtype={"dong_code8": str})
    q = pd.read_csv(QUAL, encoding="utf-8-sig")
    bad_month = set(q.loc[q.excluded == 1, "keyword_group_id"])
    p0 = load_series(RAW0)
    p0 = p0.drop(columns=[c for c in p0.columns if c in bad_month | weekly_quality(p0)])
    p2 = load_series(RAW2)
    g2 = pd.read_csv(GROUPS2, encoding="utf-8-sig")
    bad2 = {k for k in g2.keyword_group_id if k[:-1] in bad_month} | weekly_quality(p2)
    p2 = p2.drop(columns=[c for c in p2.columns if c in bad2])
    out = {"V4m": to_units_share(allocate(p0, alloc, "w_store")),
           "V4a": to_units_share(allocate(p0, alloc, "w_land"))}
    f = to_units_share(allocate(p2[[c for c in p2.columns if c.endswith("F")]], alloc, "w_store", "F"))
    l = to_units_share(allocate(p2[[c for c in p2.columns if c.endswith("L")]], alloc, "w_sk", "L"))
    out["V4"] = (f + l.reindex_like(f)) / 2
    meta = {}
    for name, frame in out.items():
        long = frame.stack().rename("share").reset_index()
        long.columns = ["week_end", "unit", "share"]
        long.to_csv(OUT / f"dong_share_{name}.csv.gz", index=False)
        meta[name] = {"units": int(frame.shape[1]), "weeks": int(frame.shape[0])}
    json.dump(meta, open(OUT / "dong_index_v4_meta.json", "w"), ensure_ascii=False, indent=1)
    print(meta)


if __name__ == "__main__":
    main()
