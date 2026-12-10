"""실험 4 유형 × 모델 성적표 (재민 src/common_score/scoring.py Scorer, 합의 지표 그대로). 2026-12-10 재현.

python -m src.gt_types.scorecard --jc <junhyeok-common 체크아웃(재민 src/common_score, steps.csv 포함)>

후보 (모두 공개 시차 fill_lastyear, 공통 형식)
  챔피언   ridge v2_final (떠오름), baseline_v2 (수준, Scorer 내장)
  M1~M5   heat_ml/stat/runs/{ly_level, recent13, ets_yoy, theta_yoy, fourier}        (재현)
  M6, M7  heat_ml/ml/runs/{huber, lightgbm}  standalone와, 챔피언처럼 작년 같은 주×수준(M1)과 1:1로 섞은 _blend (준혁 실행)
  M8, M9  v2_ly (수준), ref_adjust (떠오름)                                            (준혁 export)
유형: data/processed/types/cause_types_by_origin.csv (시점마다), 이름은 type_routing_plan.md §9
출력: reports/types_exp4/scorecard_emerging.csv, scorecard_level.csv, by_type.csv (모두 2025 '설명용')
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
COND = "ridge|base_lag0_aligned+holiday+festival_sens+semester+semester_amp"
NAMES = {"C1": "행사장", "C2": "한강·공원", "C3": "대학가", "C4": "업무지구", "C5": "관광·도심",
         "C6": "발달상권", "C7": "신흥 변화", "C8": "주거"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jc", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "reports/types_exp4")
    a = ap.parse_args()
    sys.path.insert(0, str(a.jc))
    from src.common_score.scoring import Scorer, by_type_table
    S = Scorer(jc=a.jc, peaks=ROOT / "reports/events_jh/B_peaks_explained.csv",
               source=ROOT / "data/processed/diagnose_source_change.json")
    cand = {"ridge v2_final": S.load_dir(a.jc / "heat_ml/common/runs/s4_lag_fill_lastyear", col=COND + "|blend_aligned_level")}
    for m in ("ly_level", "recent13", "ets_yoy", "theta_yoy", "fourier"):
        cand[m] = S.load_dir(ROOT / "heat_ml/stat/runs" / m / "s4_lag_fill_lastyear")
    for m in ("huber", "lightgbm"):
        sa = S.load_dir(a.jc / "heat_ml/ml/runs" / m / "s4_lag_fill_lastyear")
        cand[m] = sa
        cand[m + "_blend"] = {o: (v + cand["ly_level"][o]) / 2 for o, v in sa.items() if o in cand["ly_level"]}
    for m in ("v2_ly", "ref_adjust"):
        cand[m] = S.load_dir(a.jc / "heat_ml" / m / "runs/s4_lag_fill_lastyear")

    types = pd.read_csv(ROOT / "data/processed/types/cause_types_by_origin.csv", dtype={"unit": str}, parse_dates=["origin"])
    types = types.rename(columns={"ctype": "type"})[["origin", "unit", "type"]]
    types["type"] = types.type.map(NAMES)

    a.out.mkdir(parents=True, exist_ok=True)
    em = S.score_emerging(cand, "fill_lastyear", types=types)
    lv = S.score_level(cand, "fill_lastyear", types=types)
    em.to_csv(a.out / "scorecard_emerging.csv", index=False)
    lv.to_csv(a.out / "scorecard_level.csv", index=False)
    bt = by_type_table(em, lv)
    for k, v in bt.items():
        v.to_csv(a.out / f"by_type_{k}.csv")
        print("==", k); print(v.round(4).to_string()[:5000])


if __name__ == "__main__":
    main()
