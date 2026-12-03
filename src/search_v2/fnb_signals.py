"""개업·업종 구성 신호의 선행성 점검 (보고용, 사후 점검).

자료: data/interim/음식점_정리본.csv (인허가, 일반+휴게). category_mapping.csv의 include==0 제외.
점포 -> 행정동(2025-12-31 경계, 좌표 EPSG 5174/5179 섞임 처리) -> 주(월~일, 일요일 표시)별
  opens (인허가일), opens_trend (is_trend==1), closes (폐업일), 영업 점포 수(stock), stock_trend
신고 지연 규칙: 예측 시점 o에서 o − 5주까지의 값만 쓴다 (CLAUDE.md).
피처 (끝 주 c = o − 5):
  open_yoy     13주 개업 수 서울 비중의 1년 전 대비 로그 변화 (+1 보정)
  open_rate    26주 개업 수 / 영업 점포 수
  net_rate     26주 (개업 − 폐업) / 영업 점포 수
  trend_open   26주 개업 중 트렌드 업종 비율 − 1년 전 같은 비율
  trend_stock  영업 점포 중 트렌드 업종 비율의 1년 변화
사용: PYTHONPATH=. python3 src/search_v2/fnb_signals.py
"""
import json

import geopandas as gpd
import numpy as np
import pandas as pd

from src.search_v2.lead_screen import leadlag, resid_test, setup

ROOT = "/home/claude/heat"
GEO = f"{ROOT}/build/search_v2/out/geo/dongs.parquet"
MERGE = {"11230515": "11230536", "11230533": "11230536"}
DELAY = 5


def load_events():
    cols = ["source_type", "business_type", "permit_date", "closure_date", "status_normalized", "coordinate_x", "coordinate_y"]
    st = pd.read_csv(f"{ROOT}/data/interim/음식점_정리본.csv", usecols=cols, dtype=str, encoding="utf-8-sig")
    m = pd.read_csv(f"{ROOT}/config/category_mapping.csv", encoding="utf-8-sig")
    m = m.drop_duplicates(["source", "raw_value"]).set_index(["source", "raw_value"])
    key = list(zip(st.source_type, st.business_type))
    st["include"] = [m.include.get(k, np.nan) for k in key]
    st["trend"] = [m.is_trend.get(k, 0) for k in key]
    st = st[st.include == 1]
    st["x"] = pd.to_numeric(st.coordinate_x, errors="coerce"); st["y"] = pd.to_numeric(st.coordinate_y, errors="coerce")
    a = st.x.between(150000, 260000) & st.y.between(400000, 500000)
    b = (st.x > 800000) & (st.y > 1800000)
    pa = gpd.GeoDataFrame(st[a], geometry=gpd.points_from_xy(st[a].x, st[a].y), crs=5174).to_crs(5179)
    pb = gpd.GeoDataFrame(st[b], geometry=gpd.points_from_xy(st[b].x, st[b].y), crs=5179)
    p = gpd.GeoDataFrame(pd.concat([pa, pb]), crs=5179)
    d = gpd.read_parquet(GEO)[["dong_code8", "geometry"]]
    p = gpd.sjoin(p, d, predicate="within")
    p["unit"] = p.dong_code8.map(lambda c: MERGE.get(c, c))
    p["open"] = pd.to_datetime(p.permit_date, errors="coerce")
    p["close"] = pd.to_datetime(p.closure_date, errors="coerce")
    p = p[~((p.status_normalized == "폐업") & p.close.isna())]
    return pd.DataFrame(p[["unit", "open", "close", "trend"]]), {"stores_used": int(len(p))}


def weekly(ev, weeks, units):
    wk = lambda s: (s + pd.to_timedelta((6 - s.dt.weekday) % 7, unit="D")).dt.normalize()
    out = {}
    for name, sub, col in (("opens", ev, "open"), ("opens_trend", ev[ev.trend == 1], "open"), ("closes", ev, "close")):
        w = sub.assign(w=wk(sub[col])).dropna(subset=["w"])
        out[name] = w.groupby(["w", "unit"]).size().unstack(fill_value=0).reindex(index=weeks, columns=units, fill_value=0)
    for name, sub in (("stock", ev), ("stock_trend", ev[ev.trend == 1])):
        rows = {}
        for t in weeks:
            alive = (sub.open <= t) & (sub.close.isna() | (sub.close > t))
            rows[t] = sub[alive].groupby("unit").size()
        out[name] = pd.DataFrame(rows).T.reindex(index=weeks, columns=units).fillna(0)
    return out


def main():
    panel, M = setup()
    ev, meta = load_events()
    weeks = pd.DatetimeIndex(M.weeks)
    W = weekly(ev, weeks, list(M.dongs))
    A = {k: v.to_numpy(float) for k, v in W.items()}

    def s(X, i, n):
        return X[i - n + 1:i + 1].sum(0)

    def feats(origin, o):
        c = o - DELAY
        o13, o13p = s(A["opens"], c, 13) + 1, s(A["opens"], c - 52, 13) + 1
        stock, stockp = A["stock"][c], A["stock"][c - 52]
        o26, o26p = s(A["opens"], c, 26), s(A["opens"], c - 52, 26)
        t26, t26p = s(A["opens_trend"], c, 26), s(A["opens_trend"], c - 52, 26)
        with np.errstate(divide="ignore", invalid="ignore"):
            f = {"open_yoy": np.log(o13 / o13.sum()) - np.log(o13p / o13p.sum()),
                 "open_rate": o26 / stock,
                 "net_rate": (o26 - s(A["closes"], c, 26)) / stock,
                 "trend_open": t26 / o26 - t26p / o26p,
                 "trend_stock": A["stock_trend"][c] / stock - A["stock_trend"][c - 52] / stockp}
        f = pd.DataFrame(f, index=M.dongs).replace([np.inf, -np.inf], np.nan)
        return f

    df, summ = resid_test(feats, M)
    pos = {c: round(float((df[c].dropna() > 0).mean()), 3) for c in df.columns if c.startswith("resid_")}
    ll = {"opens": leadlag(W["opens"] + 0.0, M, w=13), "opens_trend": leadlag(W["opens_trend"] + 0.0, M, w=13)}
    out = {**meta, "delay_weeks": DELAY, "origins": len(df), "resid_mean": summ, "resid_share_origins_above_0": pos,
           "leadlag_w13 (k = 신호가 앞선 주, 신고 지연 전)": ll}
    df.to_csv(f"{ROOT}/data/processed/search_v2/fnb_signals_by_origin.csv", index=False)
    json.dump(out, open(f"{ROOT}/data/processed/search_v2/fnb_signals.json", "w"), ensure_ascii=False, indent=1, default=str)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
