"""V2b(의도어 두 묶음)·V3(서울시 121장소 이름) 수집용 검색어 묶음 만들기. config/search_plan.yaml 규칙 그대로.
- V2b: 기존 566개 묶음의 검색어를 의도어로 나눈다. F = 맛집·카페·술집, L = 데이트·가볼만한곳·핫플
- V3: 121장소 이름을 '·'로 나누고 '관광특구'·괄호 제거. 기존 묶음 검색어의 지명 부분(뿌리, 뿌리동, 뿌리역 등)과 같으면 추가하지 않는다
- 기준 조각이 V0와 같도록 원래 '문래' 묶음을 그대로 맨 앞에 넣는다(척도를 V0와 맞추기 위함)
사용: python3 src/search_v2/make_groups_v2b_v3.py <121장소 shp> <출력 csv>
"""
import re, sys
import pandas as pd, geopandas as gpd

F, L = ("맛집", "카페", "술집"), ("데이트", "가볼만한곳", "핫플")
g = pd.read_csv("data/processed/nametags/02_검색어_묶음.csv", encoding="utf-8-sig")
rows = [g[g.root == "문래"].iloc[0][["keyword_group_id", "root", "keywords"]].to_dict()]   # 기준 조각 (V0와 같음)
names = set()
for r in g.itertuples():
    kws = [k.strip() for k in r.keywords.split("|")]
    names |= {k.rsplit(" ", 1)[0] for k in kws}
    for tag, ints in (("F", F), ("L", L)):
        sub = [k for k in kws if k.rsplit(" ", 1)[1] in ints]
        rows.append({"keyword_group_id": f"{r.keyword_group_id}{tag}", "root": f"{r.root}|{tag}", "keywords": " | ".join(sub)})

p = gpd.read_file(sys.argv[1])
places = []
for r in p.itertuples():
    nm = re.sub(r"\(.*?\)", "", r.AREA_NM).replace("관광특구", "").strip()
    for part in nm.split("·"):
        part = re.sub(r"\s+", " ", part).strip()
        if part and part not in names and part not in {x[1] for x in places}:
            places.append((r.AREA_CD, part))
for i, (cd, nm) in enumerate(places, 1):
    for tag, ints in (("F", F), ("L", L)):
        rows.append({"keyword_group_id": f"PL{i:03d}{tag}", "root": f"{nm}|{tag}", "keywords": " | ".join(f"{nm} {w}" for w in ints),
                     "area_cd": cd})
out = pd.DataFrame(rows)
out.to_csv(sys.argv[2], index=False, encoding="utf-8-sig")
print(f"V2b 묶음 {2 * len(g)}개, 121장소 새 이름 {len(places)}개 (묶음 {2 * len(places)}개), 기존과 겹쳐 뺀 이름 {sum(1 for _ in p.itertuples()) and '-'}")
print("새 장소 이름:", ", ".join(n for _, n in places))
