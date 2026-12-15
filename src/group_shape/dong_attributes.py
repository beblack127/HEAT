"""Dong attribute table and two fixed dong groupings for the group-shape experiment (config/group_shape_plan.yaml).

Attributes come only from files already in the repository (no download, no mobility data after 2023):
  fnb_per_km2      restaurants per land km2 in 2023-01 (nametags/01, n_fnb_2023_01)
  stations_500m    stations whose 500 m circle overlaps the dong (nametags/05, share_500 > 0)
  sk_<type>_share  share of the dong's land area inside each commercial-area type (골목, 발달, 전통시장, 관광특구)
  water_share      1 - land_km2 / area_km2 (the Han river part of the dong)
  border_km        dong boundary on Seoul's outer edge, away from the Han river (Gyeonggi / Incheon border)
  river_km         dong boundary on the outer edge of the land polygons next to the Han river
  center_km        distance from Seoul City Hall
Groupings (k-means, k = 6, random_state 0, fixed before any score):
  attr      on the standardized attributes above (log1p for counts and lengths)
  behavior  on the 2023 weekly Seoul-share profile (as src/attn/export_panel.py), 2023 data only
Usage: python src/group_shape/dong_attributes.py <codex_root> <out_dir>
"""
import json, os, sys
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gt_refine"))
import panel as P

ROOT, OUT = sys.argv[1], sys.argv[2]
HEAT = P.HEAT
NT = os.path.join(HEAT, "data", "processed", "nametags")
os.makedirs(OUT, exist_ok=True)
K = 6

base = pd.read_csv(os.path.join(NT, "01_행정동_목록.csv"), dtype={"dong_code8": str}).set_index("dong_code8")
st = pd.read_csv(os.path.join(NT, "05_행정동_역_연결표.csv"), dtype={"dong_code8": str})
sk = pd.read_csv(os.path.join(NT, "06_행정동_상권_연결표.csv"), dtype={"dong_code8": str})
mp = json.load(open(os.path.join(NT, "_mapdata.json"), encoding="utf-8"))

# outer edges of the gu land polygons, split into river side and border side
def rings(g):
    return g["coordinates"] if g["type"] == "Polygon" else [r for p in g["coordinates"] for r in p]

KX, KY = 88.4, 111.0   # km per degree at Seoul
def edges(feats, key):
    cnt, per = {}, {}
    for f in feats:
        es = []
        for r in rings(f["geometry"]):
            pts = [(round(x, 5), round(y, 5)) for x, y in r]
            for a, b in zip(pts, pts[1:]):
                e = tuple(sorted((a, b))); es.append(e); cnt[e] = cnt.get(e, 0) + 1
        per[f["properties"].get(key)] = es
    return cnt, per

cg, _ = edges(mp["gus"]["features"], "gu")
outer = {e for e, c in cg.items() if c == 1}
riv = np.array([p for f in mp["river"]["features"] for r in rings(f["geometry"]) for p in r])
seg_a, seg_b = riv[:-1], riv[1:]

def dist_to_river_km(x, y):
    p = np.array([x, y]); ab = (seg_b - seg_a) * [KX, KY]; ap = (p - seg_a) * [KX, KY]
    t = np.clip((ap * ab).sum(1) / np.maximum((ab ** 2).sum(1), 1e-12), 0, 1)
    return float(np.min(np.hypot(*(ap - ab * t[:, None]).T)))

near = {}
for e in outer:
    mx, my = (e[0][0] + e[1][0]) / 2, (e[0][1] + e[1][1]) / 2
    near[e] = dist_to_river_km(mx, my) < 0.4
L = lambda e: float(np.hypot((e[0][0] - e[1][0]) * KX, (e[0][1] - e[1][1]) * KY))
_, pdong = edges(mp["dongs"]["features"], "dong_code8")
ov_border = {p for e in outer if not near[e] for p in e}
ov_river = {p for e in outer if near[e] for p in e}
geo = {k: {"border_km": sum(L(e) for e in es if e[0] in ov_border and e[1] in ov_border),
           "river_km": sum(L(e) for e in es if e[0] in ov_river and e[1] in ov_river)} for k, es in pdong.items()}

weeks, dongs, W, C = P.load_weekly_extended(ROOT)
A = pd.DataFrame(index=pd.Index(dongs, name="dong_code8"))
b = base.reindex(dongs)
A["fnb_per_km2"] = b.n_fnb_2023_01 / b.land_km2
A["stations_500m"] = st[st.share_500 > 0].groupby("dong_code8").station.nunique().reindex(dongs).fillna(0)
skm = sk.groupby(["dong_code8", "sangkwon_type"]).overlap_m2.sum().unstack(fill_value=0).reindex(dongs).fillna(0)
for t, name in (("골목상권", "golmok"), ("발달상권", "baldal"), ("전통시장", "market"), ("관광특구", "tourist")):
    A[f"sk_{name}_share"] = (skm.get(t, 0) / (b.land_km2 * 1e6)).clip(0, 1)
A["water_share"] = (1 - b.land_km2 / b.area_km2).clip(0, 1)
A["border_km"] = [geo.get(c, {}).get("border_km", 0.0) for c in dongs]
A["river_km"] = [geo.get(c, {}).get("river_km", 0.0) for c in dongs]
A["center_km"] = np.hypot((b.lon - 126.9779) * KX, (b.lat - 37.5663) * KY)
missing = A.index[A.isna().any(axis=1)].tolist()
A = A.fillna(A.median())

X = A.copy()
for c in ("fnb_per_km2", "stations_500m", "border_km", "river_km"):
    X[c] = np.log1p(X[c])
X = (X - X.mean()) / X.std()
A["group_attr"] = KMeans(K, n_init=10, random_state=0).fit_predict(X.to_numpy())

i23 = [i for i, w in enumerate(weeks) if w.year == 2023]
prof = W[i23] / W[i23].sum(1, keepdims=True); prof = prof / prof.mean(0)
A["group_behavior"] = KMeans(K, n_init=10, random_state=0).fit_predict(np.log(prof.T))
A["name"] = (b.gu + " " + b.dong_name).values
A.to_csv(os.path.join(OUT, "dong_attributes.csv"), float_format="%.4f")

summary = {"dongs": len(A), "filled_with_median": missing, "border_dongs(km>0.3)": int((A.border_km > 0.3).sum()),
           "river_dongs(km>0.3)": int((A.river_km > 0.3).sum())}
for g in ("group_attr", "group_behavior"):
    summary[g] = {}
    for k, d in A.groupby(g):
        summary[g][int(k)] = {"n": len(d), "examples": d.sort_values("fnb_per_km2", ascending=False).name.head(5).tolist(),
                              **{c: round(float(d[c].median()), 3) for c in ("fnb_per_km2", "stations_500m", "sk_baldal_share", "sk_golmok_share", "border_km", "river_km", "center_km")}}
json.dump(summary, open(os.path.join(OUT, "groups_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(summary, ensure_ascii=False, indent=1))
