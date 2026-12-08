"""동 화면용 예정 행사 표 (재민 부탁, 2026-12-08 재현).

python -m src.events.screen_event_table
출력: data/processed/events/screen_event_table.csv

열
  unit, dong_name, date, week_end(그 주 일요일), event, category, seats
  ratio_p25, ratio_p50, ratio_p75   같은 종류·규모 행사 날의 방문 배율(평소 대비). 2024-03-24까지 자료(event_effect_table.csv)
  effect_key, effect_days           어떤 칸의 배율을 썼나, 그 칸의 날 수
  known_from                        이 날부터 화면에 띄울 수 있음(발표 규칙, weekly_event_features.known_from)
  source                            출처(KOPIS, KBO, kleague.com, 기사 URL 등)
  (2만 석 이상인데 그 칸 자료가 없으면 1만~2만 칸을 씀)
  show                              1이면 화면에 띄움: 배율 중앙값 1.10 이상이고 날 수 5 이상인 칸만

화면 규칙(12-06 팀 합의): 핫스팟 판정 이유로 쓰지 않음, 범위(p25~p75)로, 행사장 동에만, "예정"이라고 표시, 예측선은 바꾸지 않음.
2026 화면은 예측 시점 >= known_from 인 행을만 쓴다.
"""
import pandas as pd
from pathlib import Path

from src.events.weekly_event_features import SKIP_FUTURE, known_from, seat_bin, week_end

ROOT = Path(__file__).resolve().parents[2]
EV = ROOT / "data/processed/events"


def main():
    ev = pd.read_csv(EV / "event_days.csv", dtype={"unit": str}, parse_dates=["date"], encoding="utf-8-sig")
    eff = pd.read_csv(EV / "event_effect_table.csv", encoding="utf-8-sig").set_index("key")
    ra = pd.read_csv(ROOT / "reports/events_jh/A_event_days_with_ratio.csv", dtype={"unit": str}, encoding="utf-8-sig")
    names = pd.read_csv(ROOT / "data/processed/nametags/01_행정동_목록.csv", dtype=str).set_index("dong_code8").dong_name
    cat_of = ra.drop_duplicates("category").set_index("category").cat.to_dict()

    ev = ev.loc[~ev.category.isin(SKIP_FUTURE) & ev.unit.ne("ALL")].copy()
    ev["cat"] = ev.category.map(cat_of).fillna(ev.category)
    ev["seat_bin"] = ev.seats.astype(float).map(seat_bin)
    key = ev.cat + "|" + ev.seat_bin.fillna("-").astype(str)
    ok = eff.days >= 5
    # 2만 석 이상 칸에 자료가 없으면(2024-03 전 공연 2만+ 없음) 한 단계 아래(1만~2만) 칸을 쓴다: 과장하지 않는 쪽
    down = ev.cat + "|1만~2만"
    ev["effect_key"] = key.where(key.isin(eff.index[ok]),
                                 down.where(ev.seat_bin.eq("2만+") & down.isin(eff.index[ok]),
                                            ev.cat.where(ev.cat.isin(eff.index[ok]))))
    e = eff.reindex(ev.effect_key)
    ev["ratio_p25"], ev["ratio_p50"], ev["ratio_p75"] = e.p25.to_numpy(), e.ratio.to_numpy(), e.p75.to_numpy()
    ev["effect_days"] = e.days.to_numpy()
    ev["known_from"] = [known_from(r).date() if known_from(r) != pd.Timestamp.max else pd.NaT for r in ev.itertuples()]
    ev["week_end"] = week_end(ev.date)
    ev["dong_name"] = ev.unit.map(names)
    ev["show"] = ((ev.ratio_p50 >= 1.10) & (ev.effect_days >= 5)).astype(int)
    cols = ["unit", "dong_name", "date", "week_end", "event", "category", "seats", "ratio_p25", "ratio_p50", "ratio_p75",
            "effect_key", "effect_days", "known_from", "source", "show"]
    out = ev[cols].sort_values(["date", "unit"])
    for c in ("ratio_p25", "ratio_p50", "ratio_p75"):
        out[c] = out[c].round(2)
    out.to_csv(EV / "screen_event_table.csv", index=False, encoding="utf-8-sig")
    print(len(out), "rows; show=1:", int(out["show"].sum()), "; dongs shown:", out.loc[out["show"].eq(1), "unit"].nunique())
    print(out.loc[out["show"].eq(1)].groupby("effect_key").size().sort_values(ascending=False).head(10).to_string())


if __name__ == "__main__":
    main()
