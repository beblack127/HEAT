"""검색 지수 버전(V0, V2a, V2b, V3, placebo) -> 단위(426개) × 주 서울 비중. config/search_plan.yaml 그대로.

입력
- V0·V2a: data/raw/search_weekly_2039/검색량_묶음별_주별.csv (collect_datalab.py, 주 단위 19~39세, 문래 기준)
- V2b·V3: data/raw/search_weekly_2039_v2b/검색량_묶음별_주별.csv (groups_v2b_v3.csv)
- 연결·가중치: data/processed/search_v2/links_weights.csv (이름표와 같은 연결, 2023-12-31 음식점·상권 비율),
  data/processed/search_v2/places_links.csv (121장소)
- 품질 제외: data/processed/search/검색어묶음_품질.csv(excluded) + 2022년 0인 주 26주 이상

동 지수: 칸(동네·역·권역·장소) 안 가중 평균 -> 있는 칸 평균 -> 서울 합계 대비 비중.
주 표시: 데이터랩 주(월요일 시작) -> 그 주 일요일(week_end, 팀 패널과 같음).
신설동(11230515)·용두동(11230533) -> 용신동 단위(11230536): 동 지수를 더한다.
사용: python3 src/search_v2/dong_index.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW0 = ROOT / "data/raw/search_weekly_2039/검색량_묶음별_주별.csv"
RAW2 = ROOT / "data/raw/search_weekly_2039_v2b/검색량_묶음별_주별.csv"
LINKS = ROOT / "data/processed/search_v2/links_weights.csv"
PLACES = ROOT / "data/processed/search_v2/places_links.csv"
GROUPS2 = ROOT / "data/processed/search_v2/groups_v2b_v3.csv"
QUAL = ROOT / "data/processed/search/검색어묶음_품질.csv"
OUT = ROOT / "data/processed/search_v2"
MERGE = {"11230515": "11230536", "11230533": "11230536"}


def load_series(path):
    s = pd.read_csv(path, encoding="utf-8-sig")
    s["week_end"] = pd.to_datetime(s.period) + pd.Timedelta(days=6)
    return s.pivot_table(index="week_end", columns="keyword_group_id", values="index")


def weekly_quality(piv):
    y22 = piv.loc[piv.index.year == 2022]
    return set(piv.columns[(y22 <= 0).sum() >= 26])


def tier_index(piv, links, wcol, fallback=None):
    """links: dong_code8, tier, keyword_group_id, weight column. 칸 안 가중 평균 -> 칸 평균."""
    L = links[links.keyword_group_id.isin(piv.columns)].copy()
    w = L[wcol].astype(float)
    if fallback is not None:
        w = w.where(w.notna(), L[fallback].astype(float))
    L["w"] = w.fillna(0.0)
    L = L[L.w > 0]
    L["w"] = L.w / L.groupby(["dong_code8", "tier"]).w.transform("sum")
    cols = {}
    for (dong, tier), g in L.groupby(["dong_code8", "tier"]):
        cols[(dong, tier)] = piv[g.keyword_group_id.to_numpy()].to_numpy() @ g.w.to_numpy()
    t = pd.DataFrame(cols, index=piv.index)
    t.columns = pd.MultiIndex.from_tuples(t.columns, names=["dong_code8", "tier"])
    return t.T.groupby(level=0).mean().T            # 있는 칸 평균


def to_units_share(dong):
    dong = dong.T.groupby(lambda c: MERGE.get(c, c)).sum().T
    return dong.div(dong.sum(axis=1), axis=0)


def main():
    q = pd.read_csv(QUAL, encoding="utf-8-sig")
    bad_month = set(q.loc[q.excluded == 1, "keyword_group_id"])
    links = pd.read_csv(LINKS, encoding="utf-8-sig", dtype={"dong_code8": str})
    links = links[links.usable == 1]
    meta = {"excluded_monthly_rule": len(bad_month)}
    out = {}

    p0 = load_series(RAW0)
    bad0 = bad_month | weekly_quality(p0)
    meta["V0_groups_used"] = int(len(set(p0.columns) - bad0))
    p0 = p0.drop(columns=[c for c in p0.columns if c in bad0])
    out["V0"] = to_units_share(tier_index(p0, links, "share"))          # V0: 동 육지 면적 중 이름 영역 비율 (= 원래 weight)
    out["V2a"] = to_units_share(tier_index(p0, links, "fnb_share_2325"))

    if RAW2.exists():
        p2 = load_series(RAW2)
        g2 = pd.read_csv(GROUPS2, encoding="utf-8-sig")
        base = g2.keyword_group_id.str[:-1]
        bad2 = {k for k, b in zip(g2.keyword_group_id, base) if b in bad_month} | weekly_quality(p2)
        meta["V2b_V3_groups_used"] = int(len(set(p2.columns) - bad2))
        p2 = p2.drop(columns=[c for c in p2.columns if c in bad2])
        pl = pd.read_csv(PLACES, encoding="utf-8-sig", dtype={"dong_code8": str})
        place_kg = {cd: [k for k, a in zip(g2.keyword_group_id, g2.get("area_cd")) if a == cd] for cd in pl.AREA_CD.unique()}
        for name, use_places in (("V2b", False), ("V3", True)):
            shares = []
            for tag, wcol in (("F", "fnb_share_2325"), ("L", "sk_share")):
                lk = links.assign(keyword_group_id=links.keyword_group_id + tag)
                if use_places:
                    rows = [(r.dong_code8, "장소", k, r.fnb_share, r.sk_share, r.area_share)
                            for r in pl.itertuples() for k in place_kg.get(r.AREA_CD, []) if k.endswith(tag)]
                    extra = pd.DataFrame(rows, columns=["dong_code8", "tier", "keyword_group_id", "fnb_share_2325", "sk_share", "share"])
                    lk = pd.concat([lk, extra], ignore_index=True)
                cols = [c for c in p2.columns if c.endswith(tag)]
                shares.append(to_units_share(tier_index(p2[cols], lk, wcol, fallback="share" if tag == "L" else None)))
            out[name] = (shares[0] + shares[1].reindex_like(shares[0])) / 2

    rng = np.random.default_rng(42)
    for name, frame in out.items():
        long = frame.stack().rename("share").reset_index().rename(columns={"level_1": "unit"})
        long.columns = ["week_end", "unit", "share"]
        long.to_csv(OUT / f"dong_share_{name}.csv.gz", index=False)
    meta["versions"] = list(out)
    meta["placebo_seed"] = 42
    meta["placebo_perm_note"] = "placebo는 선택된 버전에 대해 features.py에서 318개 동 사이 무작위 배정"
    json.dump(meta, open(OUT / "dong_index_meta.json", "w"), ensure_ascii=False, indent=1)
    print(meta)


if __name__ == "__main__":
    main()
