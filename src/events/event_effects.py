"""행사 ↔ 튄 날 두 방향 대조와 행사 효과 (재현, 2026-12-04). 2023-01 ~ 2025-12, 2026 자료는 읽지 않는다.

자료: 생활이동 20~39세, 목적 4+5+7, 동 × 날 원값(data/raw/mobility, 2025-12까지만). 규모 하한 = 2023 평균 하위 25% 제외.
기준값: 같은 요일 앞 4주·뒤 4주(8개, 그날 제외) 중앙값. 그 동의 다른 행사 날과, 그날과 다른 '구간'(이상 구간 안/밖,
        2025-09 원천 변경 전/후)에 있는 날은 기준에서 뺀다. 흔들림 = 8개 값의 MAD × 1.4826 (하한 기준값의 5%).
튄 날(재민 reports/peaks와 같은 규칙): 값 ≥ 1.5 × 기준값, (값 − 기준) / 흔들림 ≥ 5, 연속 3일 이하.
        그날 15% 넘는 동이 함께 튀면 서울 전체 튄 날(명절 등)로 보고 뺀다.
A. 행사 → 반응: 행사 날 값 / 기준값 (종류·좌석 구간별 중앙값, 1.2배·1.5배 넘는 비율, 튄 날 비율). 행사장 동과 붙은 이웃 동도.
B. 튄 날 → 행사: 튄 날 중 같은 동·같은 날 행사(달력)가 있는 비율, 이웃 동 행사, 공휴일, 설명 안 됨.
C. 벚꽃: 개화 후 12일 동안 동별 반응(값/기준). 해마다 같은 동이 반응하는지(연도 간 상관).
D. 주 단위 효과: 행사가 있는 주의 log(주 값 / 기준 주 값)을 행사 규모로 설명 (2023-24 학습, 2025 시험).
출력: reports/events_jh/*.csv, summary.json
"""
import glob
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from heat_ml.kr_calendar import HOLIDAYS

ROOT = Path("/home/claude/heat")
OUT = ROOT / "reports/events_jh"
LAST = "2025-12-31"
REGIMES = [("2024-08-01", "2024-10-31"), ("2025-01-02", "2025-01-24"), ("2025-03-01", "2025-04-30")]
SOURCE_CHANGE = pd.Timestamp("2025-09-01")
MERGE = {"11230515": "11230536", "11230533": "11230536"}


def load_daily():
    fs = [f for f in sorted(glob.glob(str(ROOT / "data/raw/mobility/mob_*.parquet"))) if f[-14:-8] <= LAST[:4] + LAST[5:7]]
    m = pd.concat([pd.read_parquet(f, columns=["dong_code8", "purpose", "y2030", "date"]) for f in fs])
    m = m[m.purpose.isin([4, 5, 7]) & (m.date <= LAST)]
    m["unit"] = m.dong_code8.astype(str).map(lambda c: MERGE.get(c, c))
    Y = m.groupby(["date", "unit"]).y2030.sum().unstack().sort_index()
    return Y


def regime(dates):
    r = np.zeros(len(dates), int)
    for k, (a, b) in enumerate(REGIMES, 1):
        r[(dates >= a) & (dates <= b)] = k
    r[dates >= SOURCE_CHANGE] += 10
    return r


def baseline(Y, exclude):
    """exclude: bool 배열(날 × 동) 기준에서 뺄 날. 반환: 기준값, 흔들림."""
    V = Y.to_numpy(float); n = len(V)
    reg = regime(Y.index)
    B = np.full_like(V, np.nan); S = np.full_like(V, np.nan)
    offs = [-28, -21, -14, -7, 7, 14, 21, 28]
    for t in range(n):
        idx = [t + o for o in offs if 0 <= t + o < n and reg[t + o] == reg[t]]
        if len(idx) < 4:
            continue
        W = V[idx].copy(); W[exclude[idx]] = np.nan
        ok = np.sum(np.isfinite(W), 0) >= 4
        med = np.nanmedian(W, 0); mad = np.nanmedian(np.abs(W - med), 0) * 1.4826
        B[t] = np.where(ok, med, np.nan); S[t] = np.where(ok, np.maximum(mad, 0.05 * med), np.nan)
    return pd.DataFrame(B, Y.index, Y.columns), pd.DataFrame(S, Y.index, Y.columns)


def neighbors(units):
    d = gpd.read_parquet(ROOT / "data/external/geo/emd_20251231.parquet")
    d = d[d.sidocd.astype(str) == "11"].set_geometry("geom").to_crs(5179)
    d["unit"] = d.emdcd.astype(str).str[:8].map(lambda c: MERGE.get(c, c))
    d = d.dissolve("unit").reset_index()
    j = gpd.sjoin(d[["unit", "geom"]], d[["unit", "geom"]].buffer(1).to_frame("geom").assign(u2=d.unit).set_geometry("geom"), predicate="intersects")
    j = j[j.unit != j.u2]
    return j.groupby("unit").u2.apply(set).to_dict()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    Y = load_daily()
    y23 = Y.loc[:"2023-12-31"].mean()
    keep = set(y23.index[y23 >= y23.quantile(0.25)])
    ev = pd.read_csv(ROOT / "data/processed/events/event_days.csv", dtype={"unit": str}, parse_dates=["date"])
    ev = ev[ev.date <= LAST]
    local = ev[ev.unit != "ALL"]
    E = pd.DataFrame(False, Y.index, Y.columns)
    for d, u in zip(local.date, local.unit):
        if d in E.index and u in E.columns:
            E.at[d, u] = True
    B, S = baseline(Y, E.to_numpy())
    R = Y / B
    Z = (Y - B) / S
    peak = (R >= 1.5) & (Z >= 5)
    # 연속 3일 이하
    P = peak.to_numpy().copy()
    for j in range(P.shape[1]):
        run = 0
        for t in range(P.shape[0] + 1):
            if t < P.shape[0] and P[t, j]:
                run += 1
            else:
                if run > 3:
                    P[t - run:t, j] = False
                run = 0
    peak = pd.DataFrame(P, Y.index, Y.columns)
    kp = [c for c in Y.columns if c in keep]
    city = peak[kp].mean(1) > 0.15
    peak.loc[city] = False
    nb = neighbors(list(Y.columns))
    hol = set(pd.DatetimeIndex(HOLIDAYS).normalize())
    res = {"days": [str(Y.index.min().date()), str(Y.index.max().date())], "dongs_kept": len(kp), "citywide_peak_days": [str(d.date()) for d in city[city].index]}

    # A. 행사 → 반응
    a = local[local.unit.isin(kp) & local.date.isin(Y.index)].copy()
    a = a.drop_duplicates(["date", "unit", "category"])
    a["ratio"] = [R.at[d, u] for d, u in zip(a.date, a.unit)]
    a["is_peak"] = [bool(peak.at[d, u]) for d, u in zip(a.date, a.unit)]
    a["nb_ratio"] = [np.nanmedian([R.at[d, v] for v in nb.get(u, ()) if v in R.columns]) if nb.get(u) else np.nan for d, u in zip(a.date, a.unit)]
    a["seat_bin"] = pd.cut(a.seats, [0, 5000, 10000, 20000, 1e6], labels=["3천~5천", "5천~1만", "1만~2만", "2만+"])
    a["cat"] = a.category.str.replace(r"^kopis:.*", "공연(KOPIS)", regex=True)
    g = lambda x: pd.Series({"event_days": len(x), "median_ratio": round(x.ratio.median(), 3), "share_ge_1.2": round((x.ratio >= 1.2).mean(), 3),
                             "share_ge_1.5": round((x.ratio >= 1.5).mean(), 3), "share_peak": round(x.is_peak.mean(), 3),
                             "neighbor_median_ratio": round(x.nb_ratio.median(), 3)})
    A1 = a.dropna(subset=["ratio"]).groupby("cat").apply(g)
    A2 = a.dropna(subset=["ratio"])[a.cat.isin(["공연(KOPIS)", "baseball", "football"])].groupby(["cat", "seat_bin"], observed=True).apply(g)
    A1.to_csv(OUT / "A_event_response_by_category.csv", encoding="utf-8-sig"); A2.to_csv(OUT / "A_event_response_by_seats.csv", encoding="utf-8-sig")
    a.to_csv(OUT / "A_event_days_with_ratio.csv", index=False, encoding="utf-8-sig")
    res["A_by_category"] = A1.to_dict(orient="index")

    # B. 튄 날 → 행사
    pk = peak[kp].stack(); pk = pk[pk].reset_index(); pk.columns = ["date", "unit", "p"]
    evset = set(zip(local.date, local.unit))
    pk["ratio"] = [R.at[d, u] for d, u in zip(pk.date, pk.unit)]
    pk["same_dong_event"] = [(d, u) in evset for d, u in zip(pk.date, pk.unit)]
    pk["neighbor_event"] = [any((d, v) in evset for v in nb.get(u, ())) for d, u in zip(pk.date, pk.unit)]
    blossom = ev[ev.category == "blossom_city"].date
    pk["blossom_window"] = pk.date.isin(set(blossom))
    pk["holiday"] = pk.date.isin(hol)
    pk["holiday_eve"] = pk.date.isin(set(ev[ev.category == "holiday_eve"].date))
    step = {u for u, v in json.load(open(ROOT / "data/processed/diagnose_source_change.json"))["2025-09_step_dongs_over_20pct"].items() if abs(v) > 0.2}
    pk["source_step"] = pk.unit.isin(step) & pk.date.between(pd.Timestamp("2025-08-25"), pd.Timestamp("2025-09-07"))
    names = local.groupby(["date", "unit"]).event.agg(lambda s: " / ".join(sorted(set(s)))[:200])
    pk["event_name"] = [names.get((d, u), "") or " / ".join(names.get((d, v), "") for v in nb.get(u, ()) if (d, v) in names.index)[:200]
                        for d, u in zip(pk.date, pk.unit)]
    def why(r):
        return ("같은 동 행사" if r.same_dong_event else "이웃 동 행사" if r.neighbor_event else "공휴일" if r.holiday
                else "공휴일 전날·연말" if r.holiday_eve else "벚꽃 기간" if r.blossom_window
                else "2025-09 자료 변경 전후(행사 아님)" if r.source_step else "설명 안 됨")
    pk["explained_by"] = pk.apply(why, axis=1)
    pk["size"] = pd.cut(pk.ratio, [1.5, 2, 3, 1e9], labels=["1.5~2배", "2~3배", "3배+"], right=False)
    res["B_peaks"] = {"total": len(pk), "by_reason": pk.explained_by.value_counts().to_dict(),
                      "by_size_share_explained_by_event": pk.assign(e=pk.explained_by.isin(["같은 동 행사", "이웃 동 행사"])).groupby("size", observed=True).e.mean().round(3).to_dict()}
    top = pk.groupby("unit").size().sort_values(ascending=False).head(25)
    res["B_top_peak_dongs"] = {u: {"peaks": int(n), "explained_by_event": round(float(pk[pk.unit == u].explained_by.isin(["같은 동 행사", "이웃 동 행사"]).mean()), 3)} for u, n in top.items()}
    pk.to_csv(OUT / "B_peaks_explained.csv", index=False, encoding="utf-8-sig")

    # C. 벚꽃: 개화 후 12일 동별 반응, 연도 간 상관
    bl = ev[ev.category == "blossom_city"].assign(year=lambda x: x.date.dt.year)
    resp = {}
    for yr, g2 in bl.groupby("year"):
        days = [d for d in g2.date if d in R.index]
        if days:
            resp[yr] = R.loc[days, kp].median()
    C = pd.DataFrame(resp)
    res["C_blossom"] = {"years": list(map(int, C.columns)), "median_dong_ratio_by_year": C.median().round(3).to_dict(),
                        "dongs_ratio_ge_1.2_by_year": (C >= 1.2).sum().to_dict(),
                        "rank_corr_between_years": C.rank().corr().round(3).to_dict()}
    C.to_csv(OUT / "C_blossom_dong_response.csv", encoding="utf-8-sig")

    # D. 주 단위 효과: 행사 동·주의 log(주 값 / 주 기준)
    Yw = Y.resample("W-SUN").sum(); Bw = B.resample("W-SUN").sum(min_count=7)
    LR = np.log(Yw / Bw)
    a["week"] = a.date + pd.to_timedelta((6 - a.date.dt.weekday) % 7, unit="D")
    wk = a.groupby(["week", "unit"]).agg(seat_days=("seats", lambda s: np.nansum(s)), n_days=("date", "nunique"),
                                         cats=("cat", lambda s: "|".join(sorted(set(s))))).reset_index()
    wk["lr"] = [LR.at[w, u] if w in LR.index else np.nan for w, u in zip(wk.week, wk.unit)]
    wk["size"] = [Yw.loc[:"2023-12-31", u].mean() for u in wk.unit]
    wk["x"] = np.log1p(wk.seat_days / (wk["size"] / 7))
    wk = wk.dropna(subset=["lr", "x"])
    tr, te = wk[wk.week < "2025-01-01"], wk[wk.week >= "2025-01-01"]
    X = lambda d: np.column_stack([np.ones(len(d)), d.x, d.n_days])
    beta = np.linalg.lstsq(X(tr), tr.lr, rcond=None)[0]
    pred = X(te) @ beta
    res["D_weekly"] = {"train_rows": len(tr), "test_rows": len(te), "beta(const, log1p(seat-days/daily size), event days)": np.round(beta, 4).tolist(),
                       "test_R2": round(float(1 - np.sum((te.lr - pred) ** 2) / np.sum((te.lr - te.lr.mean()) ** 2)), 3),
                       "test_MAE_no_event_term": round(float(np.mean(np.abs(te.lr))), 4), "test_MAE_with_event_term": round(float(np.mean(np.abs(te.lr - pred))), 4)}
    # D2. 동별 과거 효과: 2023-24 그 동 행사 주 평균 효과를 개수만큼 믿고(n/(n+5)) 2025 행사 주에 적용
    hist = tr.groupby("unit").lr.agg(["mean", "size"])
    shr = (hist["mean"] * hist["size"] / (hist["size"] + 5)).reindex(te.unit).fillna(0).to_numpy()
    res["D2_dong_history"] = {"test_MAE_no_event_term": round(float(np.mean(np.abs(te.lr))), 4),
                              "test_MAE_dong_history": round(float(np.mean(np.abs(te.lr - shr))), 4),
                              "test_weeks_better_worse": [int((np.abs(te.lr - shr) < np.abs(te.lr) - 1e-9).sum()), int((np.abs(te.lr - shr) > np.abs(te.lr) + 1e-9).sum())],
                              "dongs_with_history": int((hist["size"] >= 3).sum())}
    # D3. 일 단위 효과표(2023-24: 종류 × 좌석 구간 중앙 배율)로 2025 행사 주의 주 효과를 예상: log(1 + Σ(배율−1)/7)
    ad = a.dropna(subset=["ratio"]).copy()
    ad["key"] = ad.cat + "|" + ad.seat_bin.astype(str)
    eff = ad[ad.date < "2025-01-01"].groupby("key").ratio.median()
    ad["exp"] = ad.key.map(eff).fillna(1.0) - 1
    ad["week"] = ad.date + pd.to_timedelta((6 - ad.date.dt.weekday) % 7, unit="D")
    ew = ad.groupby(["week", "unit"]).exp.sum().reset_index()
    ew["pred"] = np.log1p(ew.exp.clip(lower=-0.9) / 7)
    t3 = te.merge(ew, on=["week", "unit"], how="left").fillna({"pred": 0})
    res["D3_effect_table"] = {"daily_effect_by_cat_seat(2023-24)": eff.round(3).to_dict(),
                              "test_MAE_no_event_term": round(float(np.mean(np.abs(t3.lr))), 4),
                              "test_MAE_effect_table": round(float(np.mean(np.abs(t3.lr - t3.pred))), 4),
                              "test_weeks_better_worse": [int((np.abs(t3.lr - t3.pred) < np.abs(t3.lr) - 1e-9).sum()), int((np.abs(t3.lr - t3.pred) > np.abs(t3.lr) + 1e-9).sum())],
                              "test_MAE_weeks_with_10k+_seats": [round(float(np.mean(np.abs(t3[t3.seat_days >= 10000].lr))), 4),
                                                                 round(float(np.mean(np.abs((t3.lr - t3.pred)[t3.seat_days >= 10000]))), 4)]}
    wk.to_csv(OUT / "D_event_weeks.csv", index=False, encoding="utf-8-sig")
    json.dump(res, open(OUT / "summary.json", "w"), ensure_ascii=False, indent=1, default=str)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
