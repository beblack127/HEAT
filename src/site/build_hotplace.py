"""사용자용 핫플 지도: maps/HEAT_hotplace.html

사람들이 서울에서 "다음 13주 동안 붐빌 곳(핫플)"과 "뜨는 곳"을 찾아보는 화면이다.
모든 값은 이미 만든 결과를 모아서 보여 줄 뿐, 여기서 모델을 다시 돌리지 않는다.

가져오는 것
- 지도 바탕, 역, 상권 영역, 명소, 이름표, 검색량, 음식점 개폐업: maps/HEAT_system.html (중간발표 지도)
- 예측(수준 baseline_v2 + 80% 범위, 떠오름 준혁 ridge v2_final): 재민 data/processed/site/dongs.json
  (2025-05-26 시점, 실제 값 포함)과 origin_2025-08-25/dongs.json (최신 시점)
- 예정 행사: data/processed/events/screen_event_table.csv (show = 1, 예측 시점에 발표된 것만)
- 동 유형: data/processed/types/cause_flags.csv + 음식점 12개월 증가율(시점마다, src/gt_types/cause_types.py와 같은 규칙)

시점 규칙: 화면의 각 시점에서는 그 시점에 알 수 있던 값만 보여 준다.
- 검색량: 예측 시점 일요일까지 끝난 달까지
- 음식점: 신고 지연 때문에 5주 전에 끝난 달까지 (CLAUDE.md, cause_types.py와 같음)
- 행사: known_from <= 예측 시점 일요일

사용법: python src/site/build_hotplace.py [out_html]
"""
import json
import re
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.geometry import Point, shape
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "maps" / "HEAT_hotplace.html"
SITE = ROOT / "data" / "processed" / "site"
TABS = [("fall", SITE / "origin_2025-08-25" / "dongs.json"), ("summer", SITE / "dongs.json")]
HIST_WEEKS = 52
HOT_TOP = 0.10        # 핫플 = 다음 13주 평균 상위 10% (README 현재 핫스팟 정의)
EM_TOP = 0.10         # 뜨는 곳 = 떠오름 상위 10%
TYPE_TEXT = {
    "C1": ("행사장", "큰 공연장이나 경기장이 있는 동이에요. 행사가 있는 날 방문이 크게 늘어서 주마다 출렁임이 커요."),
    "C2": ("한강·공원", "한강공원이나 큰 공원과 맞닿은 동이에요. 날씨와 계절을 많이 타요."),
    "C3": ("대학가", "대학 캠퍼스가 있는 동이에요. 개강과 방학에 따라 방문이 달라져요."),
    "C7": ("새 가게가 느는 동", "최근 1년 사이 음식점이 서울에서 가장 빠르게 늘어난 동(상위 10%) 가운데 하나예요."),
    "C4": ("업무지구", "평일에 사람이 몰리는 사무실 지역이에요."),
    "C5": ("관광·도심", "관광특구이거나 서울 도심에 있는 동이에요."),
    "C6": ("번화가", "상권이 크게 발달한 번화가예요."),
    "C8": ("생활권", ""),
}


def load_system():
    t = (ROOT / "maps" / "HEAT_system.html").read_text(encoding="utf-8")
    styles = re.findall(r"<style[^>]*>(.*?)</style>", t, re.S)
    scripts = re.findall(r"<script([^>]*)>(.*?)</script>", t, re.S)
    leaflet_css = styles[0]
    leaflet_js = next(b for a, b in scripts if "Leaflet 1.9.4" in b[:200])
    data = json.loads(next(b for a, b in scripts if 'id="data"' in a))
    return leaflet_css, leaflet_js, data


def rnd(v, k=0):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return None
    return round(float(v), k) if k else int(round(float(v)))


def month_of(d):
    return pd.Period(d, freq="M")


# ---------------- 지도 ----------------
leaflet_css, leaflet_js, S = load_system()
feats = S["dongs"]["features"]
for f in feats:
    f["properties"] = {k: f["properties"][k] for k in ("dong_code8", "gu", "dong_name")}
# 신설동 + 용두동은 예측이 하나(옛 용신동 11230536)라 한 도형으로 그린다 (재민 build_dong_page.py와 같음)
parts = [f for f in feats if f["properties"]["dong_code8"] in ("11230515", "11230533")]
polys = [p for f in parts for p in ([f["geometry"]["coordinates"]] if f["geometry"]["type"] == "Polygon" else f["geometry"]["coordinates"])]
merged = {"type": "Feature", "properties": {"dong_code8": "11230536", "gu": parts[0]["properties"]["gu"], "dong_name": "신설동·용두동"},
          "geometry": {"type": "MultiPolygon", "coordinates": polys}}
feats = [f for f in feats if f not in parts] + [merged]
S["dongs"]["features"] = feats
MERGE = {"11230515": "11230536", "11230533": "11230536"}
shp = {f["properties"]["dong_code8"]: shape(f["geometry"]).buffer(0) for f in feats}
info = {f["properties"]["dong_code8"]: f["properties"] for f in feats}


def dong_at(lon, lat):
    p = Point(lon, lat)
    for c, g in shp.items():
        if g.contains(p):
            return c
    return min(shp, key=lambda c: shp[c].distance(p))


# 줄인 좌표(소수 5자리 ≈ 1m)로 파일 크기를 줄인다
def round_geom(g, k=5):
    def r(x):
        return [round(x[0], k), round(x[1], k)] if isinstance(x[0], (int, float)) else [r(y) for y in x]
    g["coordinates"] = r(g["coordinates"])
    return g


for f in feats:
    round_geom(f["geometry"])

# ---------------- 이름표: 찾기와 동 화면의 "가까운 역·상권" ----------------
cols = S["links"]["cols"]
links = pd.DataFrame(S["links"]["rows"], columns=cols)
links["dong_code8"] = links.dong_code8.replace(MERGE)
links = links.sort_values("share", ascending=False).drop_duplicates(["dong_code8", "tier", "name"])
gwon_geo = {f["properties"]["gwon"]: shape(f["geometry"]).buffer(0) for f in S["gwon"]["features"]}

names = []   # {n: 이름, k: 종류, d: [동 코드, 먼저 보일 순서]}
for c, p in info.items():
    names.append({"n": p["dong_name"], "k": "행정동", "d": [c]})
# 동네(법정동): 법정동이 걸친 행정동, 겹친 비율 큰 순서
for nm, g in links[links.tier.eq("동네")].groupby("name"):
    ds = g.sort_values("share", ascending=False).dong_code8.tolist()
    if not any(x["n"] == nm and x["k"] == "행정동" for x in names):
        names.append({"n": nm, "k": "동네", "d": ds[:4]})
# 역: 역이 있는 동을 먼저, 그다음 역 1km 원이 많이 겹치는 동
for s in S["stations"]:
    home = dong_at(s["lon"], s["lat"])
    near = links[links.tier.eq("역") & links.name.eq(s["name"]) & links.share.ge(0.3)].dong_code8.tolist()
    ds = [home] + [c for c in near if c != home]
    names.append({"n": s["name"] + "역", "k": "역", "d": ds[:4], "ll": [round(s["lat"], 5), round(s["lon"], 5)], "line": s.get("lines", "")})
# 상권: 상권 면적의 10% 이상이 들어간 동 (이름표 상권 칸 규칙)
gwon_dongs = {}
for nm, g in gwon_geo.items():
    a = g.area
    ov = sorted(((shp[c].intersection(g).area / a, c) for c in shp if shp[c].intersects(g)), reverse=True)
    ds = [c for r, c in ov if r >= 0.10] or [ov[0][1]]
    gwon_dongs[nm] = ds
    names.append({"n": nm, "k": "상권", "d": ds[:4]})
# 명소: 들어 있는 동
lm_dong = {}
for l in S["landmarks"]:
    c = dong_at(l["lon"], l["lat"])
    lm_dong.setdefault(c, []).append(l["name"])
    names.append({"n": l["name"], "k": "명소", "d": [c]})

near = {}
for c in info:
    st = [s for s in names if s["k"] == "역" and s["d"][0] == c]
    st_names = [s["n"] for s in st]
    more = links[links.dong_code8.eq(c) & links.tier.eq("역") & links.share.ge(0.5)].name.tolist()
    st_names += [m + "역" for m in more if m + "역" not in st_names]
    gw = [nm for nm, ds in gwon_dongs.items() if c in ds]
    bj = links[links.dong_code8.eq(c) & links.tier.eq("동네") & links.share.ge(0.15)].name.tolist()
    near[c] = {"st": st_names[:5], "gw": gw[:4], "bj": [b for b in bj if b != info[c]["dong_name"]][:4], "lm": lm_dong.get(c, [])[:4]}

# ---------------- 참고 자료: 검색 관심, 음식점 ----------------
sr = S["search"]
s_months = [month_of(m) for m in sr["months"]]
s_tot = np.nansum(np.array([v["전체"] for v in sr["dong"].values()], dtype=float), axis=0)
fn = S["fnb"]
f_months = [month_of(m) for m in fn["months"]]


def search_series(c, last):
    codes = [k for k, v in MERGE.items() if v == c] or [c]
    arrs = [np.array(sr["dong"][k]["전체"], dtype=float) for k in codes if k in sr["dong"]]
    if not arrs:
        return None
    share = np.nansum(arrs, axis=0) / s_tot
    i = s_months.index(last)
    if i < 24:
        return None
    seg = share[i - 23:i + 1]
    ly, now = share[i - 14:i - 11].mean(), share[i - 2:i + 1].mean()
    base = share[i - 23:i - 11].mean()
    return {"m": str(s_months[i - 23]), "v": [rnd(x / base * 100, 1) for x in seg],
            "chg": rnd(now / ly - 1, 3) if ly > 0 else None}


def fnb_series(c, last):
    """영업 점포 S는 S[t] = S[t-1] + 개업 - 폐업(일괄 포함)이다. 한꺼번에 정리된 폐업(일괄 폐업)은 행정 정리가 많아
    그래프와 증감에서 뺀다: 창 첫 달 점포 수에서 개업 - 폐업(일괄 제외)을 더해 간다 (CLAUDE.md v_drop과 같은 뜻)."""
    codes = [k for k, v in MERGE.items() if v == c and k in fn["dong"]] or ([c] if c in fn["dong"] else [])
    if not codes:
        return None
    get = lambda key: np.sum([np.array(fn["dong"][k][key], dtype=float) for k in codes], axis=0)
    S_, O_, Cd_ = get("S"), get("O"), get("Cd")
    i = f_months.index(last)
    j = i - 23
    adj = S_[j] + np.concatenate([[0], np.cumsum(O_[j + 1:i + 1] - Cd_[j + 1:i + 1])])
    open12, close12 = O_[i - 11:i + 1].sum(), Cd_[i - 11:i + 1].sum()
    base = adj[-13]
    return {"m": str(f_months[j]), "v": [rnd(x) for x in adj], "now": rnd(S_[i]),
            "chg": rnd((open12 - close12) / base, 3) if base >= 30 else None, "open12": rnd(open12), "close12": rnd(close12)}


def event_group(name, cat):
    """야구·축구는 경기마다 따로 적지 않고 '경기장별 경기'로 묶는다."""
    venue = name.split("@")[-1].strip() if "@" in name else ""
    if cat == "baseball":
        return f"프로야구 경기 @ {venue}"
    if cat == "football":
        return f"K리그 경기 @ {venue}"
    return name


# ---------------- 유형 ----------------
flags = pd.read_csv(ROOT / "data/processed/types/cause_flags.csv", dtype={"unit": str}, encoding="utf-8-sig").set_index("unit")
by_origin = pd.read_csv(ROOT / "data/processed/types/cause_types_by_origin.csv", dtype={"unit": str})


def types_at(origin_sun):
    key = origin_sun.isoformat()
    t = by_origin[by_origin.origin.eq(key)]
    if len(t):
        return dict(zip(t.unit, t.ctype)), "cause_types_by_origin.csv"
    from src.gt_types.cause_types import growth_by_origin, ORDER
    g = growth_by_origin(flags.index.tolist(), [pd.Timestamp(origin_sun)])
    t = g.merge(flags[["C1", "C2", "C3", "C4", "C5", "C6"]], left_on="unit", right_index=True)
    t["ctype"] = "C8"
    for c in reversed(ORDER[:-1]):
        t.loc[t[c].astype(bool), "ctype"] = c
    return dict(zip(t.unit, t.ctype)), "cause_types.py 규칙으로 계산 (음식점 " + str(t.fnb_month.iloc[0]) + "까지)"


# ---------------- 행사 ----------------
ev = pd.read_csv(ROOT / "data/processed/events/screen_event_table.csv", dtype={"unit": str}, encoding="utf-8-sig")
ev = ev[ev.show.eq(1)].copy()
for c in ("date", "week_end", "known_from"):
    ev[c] = pd.to_datetime(ev[c]).dt.date


def clean_event_name(s):
    return re.sub(r"\s+", " ", str(s)).strip()


# ---------------- 시점별 예측 ----------------
tabs = {}
meta_out = {}
HIST = None
for key, path in TABS:
    F = json.loads(path.read_text(encoding="utf-8"))
    M, AX, R = F["meta"], F["history_axis"]["weeks"], F["dongs"]
    ow = date.fromisoformat(M["origin_week"])
    osun = ow + timedelta(days=6)
    OI = AX.index(M["origin_week"])
    FW = M["forecast_weeks"]
    fw0, fw1 = date.fromisoformat(FW[0]), date.fromisoformat(FW[-1]) + timedelta(days=6)
    rm = M["models"]["junhyeok_ridge"]
    prob = rm["emerging_probability_by_rank_13w"]
    s_last = month_of(osun) if (osun + timedelta(days=1)).month != osun.month else month_of(osun) - 1
    f_last = month_of(osun - timedelta(days=35)) - 1
    types, type_src = types_at(osun)
    E = ev[(ev.known_from <= osun) & (ev.date >= fw0) & (ev.date <= fw1)]

    # 핫플: 다음 13주 예측 평균 순위 (모든 동)
    fm = {c: float(np.mean(r["forecast"]["y_hat"])) for c, r in R.items()}
    order = sorted(fm, key=lambda c: -fm[c])
    hot_n = int(round(len(order) * HOT_TOP))
    lvl_rank = {c: i + 1 for i, c in enumerate(order)}
    act_rank = {}
    if M.get("has_actual"):
        am = {c: float(np.mean(r["actual"]["y"])) for c, r in R.items() if r.get("actual")}
        act_rank = {c: i + 1 for i, c in enumerate(sorted(am, key=lambda c: -am[c]))}

    D = {}
    for c, r in R.items():
        f = r["forecast"]
        e = (r.get("models") or {}).get("junhyeok_ridge", {}).get("emerging")
        di = r.get("data_issue") or {}
        rec = {
            "f": [rnd(v) for v in f["y_hat"]], "lo": [rnd(v) for v in f["lo80"]], "hi": [rnd(v) for v in f["hi80"]],
            "rec13": rnd(f["parts"]["recent_13w_mean"]), "ly13": rnd(f["parts"]["last_year_mean"]),
            "lr": lvl_rank[c], "warn": bool(r["reliability"]["warn"]),
            "hol": {w: [x.split("_")[0] for x in v] for w, v in r["context"]["holiday_weeks"].items()},
            "ty": types.get(c, "C8"),
        }
        if e and not di.get("flag") and not di.get("emerging_excluded"):
            rec["er"], rec["eof"] = e["rank"], e["of"]
            rec["es"] = rnd(e["score"], 4)
            rec["ep"] = rnd(e["probability"], 3)
            if e.get("actual"):
                rec["ea"] = [e["actual"]["rank"], bool(e["actual"]["in_true_top10pct"])]
        elif e:
            rec["eskip"] = "data"   # 자료 집계가 바뀐 동: 뜨는 곳 순위에서 뺌
        else:
            rec["eskip"] = "transfer" if di.get("emerging_excluded") else "small"
        if r.get("actual"):
            rec["a"] = [rnd(v) for v in r["actual"]["y"]]
            rec["ar"] = act_rank.get(c)
        e_rows = E[E.unit.eq(c)].sort_values("date")
        if len(e_rows):
            rec["ev"] = [{"d": d.isoformat(), "n": clean_event_name(n), "g": event_group(clean_event_name(n), cat), "lo": rnd(a, 1), "hi": rnd(b, 1)}
                         for d, n, a, b, cat in zip(e_rows.date, e_rows.event, e_rows.ratio_p25, e_rows.ratio_p75, e_rows.category)]
        ss = search_series(c, s_last)
        if ss:
            rec["sr"] = ss
        fs = fnb_series(c, f_last)
        if fs:
            rec["fn"] = fs
        D[c] = rec
    # 뜨는 곳 순위: 자료 집계가 바뀐 동을 뺀 뒤 1위부터 다시 매긴다 (모델 순위는 er0로 남김).
    # 확률(ep)은 모델 순위대에서 정해진 값이라 그대로 둔다.
    elig = sorted((c for c in D if "er" in D[c]), key=lambda c: D[c]["er"])
    for k, c in enumerate(elig, 1):
        D[c]["er0"], D[c]["er"], D[c]["eof"] = D[c]["er"], k, len(elig)
    n_em = len(elig)
    # 과거 전체(2023-01부터): 두 시점 파일의 겹치는 주는 값이 같아(확인함) 가장 긴 것 하나만 넣고, 각 탭은 oi까지만 쓴다
    if HIST is None or len(AX) > len(HIST["ax"]):
        HIST = {"ax": AX, "y": {c: [rnd(v) for v in R[c]["history"]["y_corrected"]] for c in R}}
    assert HIST["ax"][:len(AX)] == AX or AX[:len(HIST["ax"])] == HIST["ax"]
    tabs[key] = {"origin": M["origin_week"], "osun": osun.isoformat(), "fw": FW,
                 "oi": OI, "has_actual": bool(M.get("has_actual")),
                 "prob": prob, "hot_n": hot_n, "em_n": int(round(n_em * EM_TOP)),
                 "s_last": str(s_last), "f_last": str(f_last), "dongs": D}
    meta_out[key] = {"origin": M["origin_week"], "types": type_src, "events": int(len(E)), "event_dongs": int(E.unit.nunique()),
                     "hot_n": hot_n, "em_n": tabs[key]["em_n"], "dongs": len(D)}

data = {
    "geo": {"dongs": S["dongs"], "gus": S["gus"], "gu_labels": S["gu_labels"], "river": S["river"],
            "gwon": {"type": "FeatureCollection", "features": [
                {"type": "Feature", "properties": {"n": f["properties"]["gwon"]}, "geometry": round_geom(f["geometry"])} for f in S["gwon"]["features"]]},
            "st": [{"n": s["name"], "ll": [round(s["lat"], 5), round(s["lon"], 5)]} for s in S["stations"]]},
    "names": names, "near": near, "types": {k: list(v) for k, v in TYPE_TEXT.items()}, "tabs": tabs,
    "hist": HIST, "fix": [["2024-08-01", "2024-10-31"], ["2025-01-01", "2025-01-31"], ["2025-03-01", "2025-04-30"]],
}
tpl = (ROOT / "src" / "site" / "hotplace.html").read_text(encoding="utf-8")
title_font = (ROOT / "src" / "site" / "title_font.css").read_text(encoding="utf-8")   # make_title_font.py
html = (tpl.replace("{{TITLE_FONT}}", title_font).replace("{{LEAFLET_CSS}}", leaflet_css).replace("{{LEAFLET_JS}}", leaflet_js)
        .replace("{{DATA}}", json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")))
assert "{{" not in html
OUT.write_text(html, encoding="utf-8")
print(f"wrote {OUT} ({len(html) / 1e6:.2f} MB)")
print(json.dumps(meta_out, ensure_ascii=False, indent=1))
print("names:", {k: sum(1 for x in names if x['k'] == k) for k in ('행정동', '동네', '역', '상권', '명소')})
