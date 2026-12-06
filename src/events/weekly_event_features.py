"""행사 달력 → 동·주 입력 (모델링 쪽에 넘길 표). 2026-12-06 재현.

python -m src.events.weekly_event_features

입력
  data/processed/events/event_days.csv            동·날 행사 (원인 이름, 종류, 좌석, 발표 방식, KOPIS 등록일)
  reports/events_jh/A_event_days_with_ratio.csv   행사 날 배율(같은 요일 앞뒤 4주 중앙값 대비)
출력 (data/processed/events/)
  event_effect_table.csv          종류×좌석 구간 배율 중앙값(ratio, 모델 입력)과 범위 p10·p25·p75·p90(화면 설명용). **2024-03-24까지의 날만**으로 정함(첫 예측 시점 2024-03-31 전)
  event_weeks_known.csv.gz        origin, unit, week_end, ev_mult, ev_seat_days, ev_days, ev_names
                                  예측 시점(origin, 일요일)마다 그 시점에 **이미 발표된** 행사만으로 만든 미래 13주 값
  event_weeks_history.csv         unit, week_end, 같은 열. 지나간 주(이미 일어난 행사 전부). week_end <= origin인 주에 씀

값
  ev_mult       = log(1 + Σ(배율 − 1) / 7)   그 주(월~일) 행사 날 배율의 합을 주 평균 효과로 바꾼 것. 0 = 행사 없음
  ev_seat_days  = Σ 좌석(또는 관중) 수, ev_days = 행사가 있는 날 수, ev_names = 행사 이름(확인용)

넣는 행사: 공연(KOPIS 3천 석 이상), 프로야구, K리그, A매치·친선전, MLB, 축제(여의도 봄꽃·석촌호수 포함), 대학 축제
빼는 행사: 벚꽃 서울 개화 기간(동 단위가 아닌 ALL), 대학 개강(ridge의 semester 입력과 겹침), 공휴일 전날(holiday 입력과 겹침, 서울 전체 단위),
          국회 앞 집회(미리 알 수 없음; 지나간 주 표에는 넣음)

"발표된 행사" 규칙 (보수적으로)
  KOPIS 공연        등록일 <= origin
  프로야구          10-08 전 경기: 그해 02-01부터(정규 시즌 일정). 10-08 이후(포스트시즌·재편성): 경기 7일 전부터
  K리그             1~9월 경기: 그해 02-01부터. 10~12월(파이널 라운드): 그해 09-01부터
  A매치·MLB 등      경기 30일 전부터
  축제·대학 축제    행사 30일 전부터
  집회              미리 모름
"""
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EV = ROOT / "data/processed/events/event_days.csv"
RATIO = ROOT / "reports/events_jh/A_event_days_with_ratio.csv"
OUT = ROOT / "data/processed/events"
CUT = pd.Timestamp("2024-03-24")            # 효과표는 이 날까지만 (첫 예측 시점 2024-03-31 전)
H = 13
SKIP_FUTURE = {"univ_term", "holiday_eve", "rally"}
SKIP_ALL = {"univ_term", "holiday_eve"}


def seat_bin(s):
    if pd.isna(s):
        return np.nan
    return "3천~5천" if s < 5000 else "5천~1만" if s < 10000 else "1만~2만" if s < 20000 else "2만+"


def known_from(r):
    d, y = r.date, r.date.year
    if r.announce == "listing":
        return pd.Timestamp(r.registered)
    if r.category == "baseball":
        return pd.Timestamp(y, 2, 1) if d < pd.Timestamp(y, 10, 8) else d - pd.Timedelta(days=7)
    if r.category == "football":
        return pd.Timestamp(y, 2, 1) if d.month <= 9 else pd.Timestamp(y, 9, 1)
    if r.announce in ("announced", "annual"):
        return d - pd.Timedelta(days=30)
    if r.announce == "forecast":
        return pd.Timestamp(y, 2, 20)
    if r.announce == "calendar":
        return d - pd.Timedelta(days=366)
    return pd.Timestamp.max                      # sudden


def week_end(d):
    return d + pd.to_timedelta((6 - d.dt.weekday) % 7, unit="D")


def weekly(e):
    g = e.groupby(["unit", "week_end"])
    w = g.agg(x=("x", "sum"), ev_seat_days=("seats", lambda s: float(np.nansum(s))), ev_days=("date", "nunique"),
              ev_names=("event", lambda s: " | ".join(sorted(set(s)))[:300])).reset_index()
    w["ev_mult"] = np.log1p(w.pop("x").clip(lower=-0.9 * 7) / 7)
    return w[["unit", "week_end", "ev_mult", "ev_seat_days", "ev_days", "ev_names"]]


def main():
    ev = pd.read_csv(EV, dtype={"unit": str}, parse_dates=["date"], encoding="utf-8-sig")
    ra = pd.read_csv(RATIO, dtype={"unit": str}, parse_dates=["date"], encoding="utf-8-sig")
    cat_of = ra.drop_duplicates("category").set_index("category").cat.to_dict()
    ev["cat"] = ev.category.map(cat_of).fillna(ev.category)
    ev["seat_bin"] = ev.seats.astype(float).map(seat_bin)
    ev = ev.loc[~ev.category.isin(SKIP_ALL) & ev.unit.ne("ALL")].copy()     # 벚꽃(서울 전체 ALL)은 동 단위가 아니라 뺌

    # 효과표: 2024-03-24까지의 행사 날만, 종류×좌석 구간 중앙값 → 없으면 종류 중앙값 → 없으면 1
    tr = ra.loc[ra.date.le(CUT) & ra.ratio.notna()].copy()
    tr["key"] = tr.cat + "|" + tr.seat_bin.fillna("-").astype(str)
    by_key = tr.groupby("key").ratio.agg(["median", "size"])
    by_cat = tr.groupby("cat").ratio.agg(["median", "size"])
    q = lambda g, p: g.ratio.quantile(p)
    spread = lambda g: pd.DataFrame({"p10": q(g, .1), "p25": q(g, .25), "p75": q(g, .75), "p90": q(g, .9)})
    table = pd.concat([by_key.join(spread(tr.groupby("key"))).assign(level="cat|seat"),
                       by_cat.join(spread(tr.groupby("cat"))).assign(level="cat")]).rename(columns={"median": "ratio", "size": "days"})
    table = table[["level", "days", "ratio", "p10", "p25", "p75", "p90"]]   # ratio(중앙값)는 모델 입력, p10~p90은 화면 설명용
    table.index.name = "key"
    table.round(4).to_csv(OUT / "event_effect_table.csv", encoding="utf-8-sig")
    key = ev.cat + "|" + ev.seat_bin.fillna("-").astype(str)
    k_ok = by_key.loc[by_key["size"] >= 5, "median"]
    c_ok = by_cat.loc[by_cat["size"] >= 5, "median"]
    ev["eff"] = key.map(k_ok).fillna(ev.cat.map(c_ok)).fillna(1.0)
    ev["x"] = ev.eff - 1
    ev["week_end"] = week_end(ev.date)
    ev["known"] = [known_from(r) for r in ev.itertuples()]

    hist = weekly(ev)
    hist.to_csv(OUT / "event_weeks_history.csv", index=False, encoding="utf-8-sig")

    fut = ev.loc[~ev.category.isin(SKIP_FUTURE)]
    rows = []
    for o in pd.date_range("2023-01-01", "2026-12-27", freq="W-SUN"):
        sel = fut.loc[fut.week_end.gt(o) & fut.week_end.le(o + pd.Timedelta(weeks=H)) & fut.known.le(o)]
        if len(sel):
            rows.append(weekly(sel).assign(origin=o))
    known = pd.concat(rows, ignore_index=True)[["origin", "unit", "week_end", "ev_mult", "ev_seat_days", "ev_days", "ev_names"]]
    known.to_csv(OUT / "event_weeks_known.csv.gz", index=False, compression="gzip", encoding="utf-8-sig")

    # 점검: 미래 표의 값은 같은 주 지나간 표의 값보다 클 수 없다(발표된 행사만 들어가므로)
    chk = known.merge(hist, on=["unit", "week_end"], suffixes=("", "_h"))
    assert (chk.ev_days <= chk.ev_days_h).all()
    print("effect table (cut 2024-03-24):")
    print(table.sort_values("days", ascending=False).head(20).round(3).to_string())
    print("history dong-weeks", len(hist), "| known rows", len(known), "origins", known.origin.nunique())
    print("share of future event dong-weeks known at origin (2024-03-31..2025-06-01, h<=13):")
    m = known.origin.between("2024-03-31", "2025-06-01")
    full = []
    for o in known.loc[m, "origin"].unique():
        full.append(len(weekly(fut.loc[fut.week_end.gt(o) & fut.week_end.le(o + pd.Timedelta(weeks=H))])))
    print(round(m.sum() / sum(full), 3))


if __name__ == "__main__":
    main()
