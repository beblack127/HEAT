"""보조 지표 실행 (부록용, 판정 아님). 2025 설명용 시점, 공개 시차 fill_lastyear.

  python src/common_score/run_extra_metrics.py --jc <junhyeok-common> --peaks B_peaks_explained.csv \
      --source diagnose_source_change.json --events data/processed/events/event_weeks_known.csv.gz --out reports/common_score/extra_metrics

후보: ridge v2_final(팀 떠오름 대표) + Scorer 내장 baseline_v2, gate x=0.40 + 기준선 작년 같은 주, 지속.
--extra name=path 로 공통 형식 예측 폴더를 더 넣을 수 있다 (마지막 열).
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common_score.scoring import Scorer
from src.common_score.extra_metrics import extra_level, extra_emerging, summary

ap = argparse.ArgumentParser()
for k in ("jc", "peaks", "source", "events", "out"):
    ap.add_argument(f"--{k}", required=True)
ap.add_argument("--extra", action="append", default=[])
A = ap.parse_args()
S = Scorer(A.jc, A.peaks, A.source)
from heat_ml.common.score_rule import COND

C = {"ridge v2_final": S.load_dir(S.jc / "heat_ml/common/runs/s4_lag_fill_lastyear", col=COND + "|blend_aligned_level")}
for x in A.extra:
    n, p = x.split("=", 1)
    C[n] = S.load_dir(p)
lv = extra_level(S, C, "fill_lastyear", events=A.events)
em = extra_emerging(S, C, "fill_lastyear")
out = Path(A.out); out.mkdir(parents=True, exist_ok=True)
lv.to_csv(out / "extra_level_by_origin.csv", index=False)
em.to_csv(out / "extra_emerging_by_origin.csv", index=False)
T = summary(lv, em)
for k, v in T.items():
    v.to_csv(out / f"summary_{k}.csv")
    print(f"== {k}\n{v.to_string()}\n")
json.dump({"level_origins": int(lv.origin.nunique()), "emerging_origins": int(em.origin.nunique())}, open(out / "counts.json", "w"))
