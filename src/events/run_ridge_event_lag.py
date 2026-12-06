"""챔피언 ridge(v2_final) + 행사 입력, 공개 시차 조건. 2026-12-06 재현 (준혁·경호 부탁용).

junhyeok-common 체크아웃에서 실행한다(heat_ml/common/release_lag.py가 거기 있음):
  git checkout origin/jaehyun-search -- src/events/run_ridge_event_lag.py \
      data/processed/events/event_weeks_known.csv.gz data/processed/events/event_weeks_history.csv
  python -m src.events.run_ridge_event_lag --mode fill_lastyear [--shard 0/4] [--only 2024-03-31]

입력 열 두 개를 챔피언 조건에 더한다(조건 이름 ...+event):
  event_mult     그 주(예측 대상 주)의 예상 행사 효과 log(1 + Σ(배율−1)/7). 예측 시점(origin)에 **이미 발표된** 행사만
                 (data/processed/events/event_weeks_known.csv.gz, origin·unit·week_end로 찾음, 없으면 0)
  event_mult_ly  비교 대상 작년 주(festival.counterpart)에 있던 행사 효과. 작년 값이 행사로 부풀었는지 알려 준다
                 (data/processed/events/event_weeks_history.csv, 지나간 주는 모두 알려진 사실)
배율은 2024-03-24까지의 행사 날로만 정했다(첫 예측 시점 전, src/events/weekly_event_features.py).
나머지(모델, 튜닝, 시차 규칙, 51개 시점, 출력 형식)는 heat_ml.common.run_ridge_lag와 같다.
출력: heat_ml/common/runs/s4_lag_<mode>_event/ridge_<origin>.csv.gz (열 이름 ridge|<CONDITION>+event|...)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from heat_dl.s4 import S4Panel
from heat_ml import models
from heat_ml.common.release_lag import MODES, LagMixin, ShiftLevelMixin, check_calendar, forecast_lag
from heat_ml.common.run_ridge import CONDITION, origin_dates
from heat_ml.festival import FestivalMixin, counterpart, with_mixins
from heat_ml.level import LevelMixin
from heat_ml.semester import SemesterMixin

ROOT = Path(__file__).resolve().parents[2]
EVENT_COLS = ("event_mult", "event_mult_ly")
models.EXTRA_GROUPS["event"] = EVENT_COLS
COND = CONDITION + "+event"
NAME = f"ridge|{COND}"
KEYS = ["origin", "unit", "week_end"]


def _load():
    known = pd.read_csv(ROOT / "data/processed/events/event_weeks_known.csv.gz", dtype={"unit": str},
                        parse_dates=["origin", "week_end"], encoding="utf-8-sig")
    hist = pd.read_csv(ROOT / "data/processed/events/event_weeks_history.csv", dtype={"unit": str},
                       parse_dates=["week_end"], encoding="utf-8-sig")
    k = known.set_index(["origin", "unit", "week_end"]).ev_mult
    h = hist.set_index(["unit", "week_end"]).ev_mult
    return k[~k.index.duplicated()], h[~h.index.duplicated()]


KNOWN, HIST = _load()


class EventMixin:
    """맨 위에 둔다: 다른 입력이 다 만들어진 examples에 행사 열 두 개를 붙인다."""

    def examples(self, origins, label_cutoff=None):
        frame = super().examples(origins, label_cutoff)
        if frame.empty:
            return frame
        idx = pd.MultiIndex.from_arrays([pd.DatetimeIndex(frame.origin), frame.unit, pd.DatetimeIndex(frame.week_end)])
        frame["event_mult"] = KNOWN.reindex(idx).fillna(0.0).to_numpy()
        cp = {w: counterpart(w) for w in pd.DatetimeIndex(frame.week_end).unique()}
        ly = pd.MultiIndex.from_arrays([frame.unit, pd.DatetimeIndex(frame.week_end.map(cp))])
        frame["event_mult_ly"] = HIST.reindex(ly).fillna(0.0).to_numpy()
        return frame


def event_panel(mode):
    panel = with_mixins(S4Panel(), EventMixin, ShiftLevelMixin, FestivalMixin, SemesterMixin, LevelMixin, LagMixin)
    panel.drop_pre_shift = False
    panel._lag_init(mode)
    return panel


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=MODES, required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--only", help="one origin (Sunday), for a smoke test")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    check_calendar()
    out = a.out or ROOT / f"heat_ml/common/runs/s4_lag_{a.mode}_event"
    out.mkdir(parents=True, exist_ok=True)
    origins = sorted(set(origin_dates("masked13")) | set(origin_dates("pool40")))
    if a.only:
        origins = [pd.Timestamp(a.only)]
    k, n = map(int, a.shard.split("/"))
    todo = [o for o in origins[k::n] if not (out / f"ridge_{o.date()}.csv.gz").is_file()]
    if not todo:
        return
    panel = event_panel(a.mode)
    for origin in todo:
        t0 = time.time()
        pred, future, audit = forecast_lag(panel, origin, COND)
        wide = future[[*KEYS, "h", "y", "seasonal", "seasonal_aligned_level", *EVENT_COLS]].copy()
        wide[f"{NAME}|standalone"] = pred
        wide[f"{NAME}|blend"] = (pred + wide.seasonal.to_numpy()) / 2
        wide[f"{NAME}|blend_aligned_level"] = (pred + wide.seasonal_aligned_level.to_numpy()) / 2
        path = out / f"ridge_{origin.date()}.csv.gz"
        tmp = path.with_suffix(".tmp.gz")
        wide.to_csv(tmp, index=False, compression="gzip")
        tmp.replace(path)
        audit.update(mode=a.mode, seconds=round(time.time() - t0, 1),
                     event_rows=int((wide.event_mult > 0).sum()), event_ly_rows=int((wide.event_mult_ly > 0).sum()))
        (out / f"ridge_{origin.date()}.json").write_text(json.dumps(audit, default=str))
        print(a.mode, origin.date(), audit, flush=True)


if __name__ == "__main__":
    main()
