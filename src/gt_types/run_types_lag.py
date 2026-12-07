"""실험 3 a_ens를 공개 시차(release lag) 조건으로 돌린다. 2026-12-06 재현.

junhyeok-common 체크아웃에서 실행해야 한다(heat_ml/common/release_lag.py가 거기 있음):
  git checkout origin/jaehyun-search -- src/gt_types data/processed/types/dong_types.csv
  python -m src.gt_types.run_types_lag --mode fill_lastyear [--shard 0/4] [--only 2024-03-31]

- 모델·튜닝은 heat_ml.common.run_ridge_lag와 같다(forecast_lag: 튜닝 묶음이 a(origin)에서 끝나고, 학습 라벨은 a(c)까지).
- 차이는 하나: k = 3, 4, 5, 6 묶음마다 유형별로 ridge를 따로 학습 → 네 묶음 예측 평균 (run_types.py a_ens와 같음).
- 출력: heat_ml/types/runs/a_ens/s4_lag_<mode>/ridge_<origin>.csv.gz
  열 이름은 run_ridge_lag와 같다(ridge|<CONDITION>|standalone, blend, blend_aligned_level).
  재민 src/common_score/score_common.py --a_ens heat_ml/types/runs/a_ens 가 마지막 열(blend_aligned_level)을 읽는다.
- 시점: masked13 34개(떠오름 채점용). --origins all 이면 pool40까지 51개.
- 위약(유형 대신 무작위 묶음): --types data/processed/types/dong_types_random.csv --out heat_ml/types/runs/a_ens_random/s4_lag_<mode>
  같은 묶음 크기로 동만 무작위로 섞은 표. a_ens 이득이 '유형' 덕인지 '여러 모델 평균' 덕인지 가린다.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from heat_dl.s4 import S4Panel
from heat_ml.common.release_lag import MODES, ShiftLevelMixin, LagMixin, check_calendar, forecast_lag
from heat_ml.common.run_ridge import CONDITION, origin_dates
from heat_ml.festival import FestivalMixin, with_mixins
from heat_ml.level import LevelMixin
from heat_ml.semester import SemesterMixin

ROOT = Path(__file__).resolve().parents[2]
TYPES = None   # main()에서 --types 파일로 읽음 (기본 data/processed/types/dong_types.csv)
KS = ("k3", "k4", "k5", "k6")
NAME = f"ridge|{CONDITION}"
KEYS = ["origin", "unit", "week_end"]


class TypeMixin:
    """맨 위에 둔다. examples를 캐시하고, subset이 정해지면 그 유형의 동만 돌려준다."""
    subset = None

    def examples(self, origins, label_cutoff=None):
        cache = self.__dict__.setdefault("_ex_cache", {})
        key = (tuple(pd.DatetimeIndex(origins)), label_cutoff, getattr(self, "_label_cut", None))
        if key not in cache:
            if len(cache) > 8:
                cache.clear()
            cache[key] = super().examples(origins, label_cutoff)
        frame = cache[key]
        if self.subset is None or frame.empty:
            return frame
        return frame.loc[frame.unit.isin(self.subset)].reset_index(drop=True)


def lag_type_panel(mode):
    panel = with_mixins(S4Panel(), TypeMixin, ShiftLevelMixin, FestivalMixin, SemesterMixin, LevelMixin, LagMixin)
    panel.drop_pre_shift = False
    panel._lag_init(mode)
    return panel


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=MODES, required=True)
    ap.add_argument("--origins", choices=["masked13", "all"], default="masked13")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--only", help="one origin (Sunday), for a smoke test")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--types", type=Path, default=ROOT / "data/processed/types/dong_types.csv",
                    help="유형 표(unit, k3..k6). 위약: data/processed/types/dong_types_random.csv")
    a = ap.parse_args()
    global TYPES
    TYPES = pd.read_csv(a.types, dtype={"unit": str}).set_index("unit")
    check_calendar()
    out = a.out or ROOT / f"heat_ml/types/runs/a_ens/s4_lag_{a.mode}"
    out.mkdir(parents=True, exist_ok=True)
    origins = sorted(set(origin_dates("masked13")) | (set(origin_dates("pool40")) if a.origins == "all" else set()))
    if a.only:
        origins = [pd.Timestamp(a.only)]
    k, n = map(int, a.shard.split("/"))
    todo = [o for o in origins[k::n] if not (out / f"ridge_{o.date()}.csv.gz").is_file()]
    if not todo:
        return
    panel = lag_type_panel(a.mode)
    for origin in todo:
        t0 = time.time()
        panel.subset = None
        future = panel.examples([origin])
        index = pd.MultiIndex.from_frame(future[["unit", "week_end"]])
        preds, audit = [], {}
        for kk in KS:
            p = pd.Series(np.nan, index=index)
            for j, units in TYPES.groupby(kk).groups.items():
                panel.subset = set(units)
                pj, sub, au = forecast_lag(panel, origin, CONDITION)
                p.loc[pd.MultiIndex.from_frame(sub[["unit", "week_end"]])] = pj
                audit[f"{kk}_{j}"] = {"params": au["params"], "last_label": au["last_label"]}
            panel.subset = None
            preds.append(p.to_numpy())
        pred = np.nanmean(np.vstack(preds), axis=0)
        assert np.isfinite(pred).all()
        wide = future[[*KEYS, "h", "y", "seasonal", "seasonal_aligned_level"]].copy()
        wide[f"{NAME}|standalone"] = pred
        wide[f"{NAME}|blend"] = (pred + wide.seasonal.to_numpy()) / 2
        wide[f"{NAME}|blend_aligned_level"] = (pred + wide.seasonal_aligned_level.to_numpy()) / 2
        path = out / f"ridge_{origin.date()}.csv.gz"
        tmp = path.with_suffix(".tmp.gz")
        wide.to_csv(tmp, index=False, compression="gzip")
        tmp.replace(path)
        (out / f"ridge_{origin.date()}.json").write_text(json.dumps(
            {"mode": a.mode, "known_week": au["known_week"], "seconds": round(time.time() - t0, 1), "types": audit}, default=str))
        print("a_ens", a.mode, origin.date(), round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
