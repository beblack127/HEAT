"""실험 4 모델 M6 강건 ridge(Huber), M7 LightGBM — 챔피언 ridge v2_final과 같은 피처, 공개 시차 fill_lastyear. 2026-12-09 재현.

junhyeok-common 체크아웃에서 실행(heat_ml/common/release_lag.py 필요):
  git checkout origin/jaehyun-search -- src/gt_types/run_ml_lag.py
  touch src/__init__.py src/gt_types/__init__.py
  python -m src.gt_types.run_ml_lag --model huber    --shard 0/4     # 0/4 ~ 3/4
  python -m src.gt_types.run_ml_lag --model lightgbm --shard 0/4

forecast_lag(release_lag.py)와 같은 규칙: 튜닝 두 13주 묶음은 a(origin)에서 끝나고, 학습 라벨은 a(origin)까지.
  huber     sklearn HuberRegressor(epsilon=1.35), L2 alpha는 ridge와 같은 격자(0.1, 1, 10, 100, 1000)에서 튜닝.
            튄 주(큰 잔차)에 제곱 대신 절댓값 벌점을 줘서 덜 끌려간다. 피처 표준화는 heat_ml.models.design(ridge)와 같음.
  lightgbm  heat_ml.models.tune(staged=True), 준혁 candidates.lightgbm_v2_final과 같은 격자·조기 종료, seed 42.
출력: heat_ml/ml/runs/<model>/s4_lag_fill_lastyear/ridge_<origin>.csv.gz (열 origin, unit, week_end, h, y, pred) + .json
시점: masked13 ∪ pool40 = 51개.
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np

from heat_ml.common.release_lag import check_calendar, lag_panel, last_known_week
from heat_ml.common.run_ridge import CONDITION, origin_dates
from heat_ml.data import HORIZON, WEEK
from heat_ml.models import RIDGE, design, fit_predict, restore, tune, wape

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
KEYS = ["origin", "unit", "week_end", "h", "y"]


def huber_fit_predict(alpha, x, y, vx):
    from sklearn.linear_model import HuberRegressor
    m = HuberRegressor(epsilon=1.35, alpha=alpha, max_iter=300, fit_intercept=True).fit(x, np.log1p(y))
    return restore(m.predict(vx))


def huber_tune(panel, cutoff):
    folds = []
    for inner in (cutoff - 2 * HORIZON * WEEK, cutoff - HORIZON * WEEK):
        train = panel.training(inner)
        valid = panel.examples([inner]).dropna(subset=["y"])
        x, vx = design(train, valid, CONDITION, "ridge")
        folds.append((train.y.to_numpy(), valid.y.to_numpy(), x, vx))
    scores = {}
    for p in RIDGE:
        scores[p["alpha"]] = float(np.mean([wape(vy, huber_fit_predict(p["alpha"], x, ty, vx)) for ty, vy, x, vx in folds]))
    best = min(scores, key=scores.get)
    return best, scores


def forecast(panel, origin, model):
    a = last_known_week(origin)
    train = panel.training(origin)
    if train.week_end.max() > a:
        raise AssertionError("training label after the last published week")
    future = panel.examples([origin])
    x, vx = design(train, future, CONDITION, "ridge" if model == "huber" else "lightgbm")
    if model == "huber":
        alpha, scores = huber_tune(panel, a)
        pred = huber_fit_predict(alpha, x, train.y.to_numpy(), vx)
        audit = {"alpha": alpha, "tune_wape": scores}
    else:
        params, steps, _ = tune(panel, a, "lightgbm", CONDITION, 4, staged=True)
        pred, _ = fit_predict("lightgbm", params, x, train.y, vx, 4, steps)
        audit = {"params": params, "iterations": steps}
    audit.update(known_week=str(a.date()), last_label=str(train.week_end.max().date()), training_rows=len(train))
    return pred, future, audit


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=["huber", "lightgbm"], required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--only")
    ap.add_argument("--final2026", action="store_true", help="2026 최종 시험 시점 30개(2026-01-04~07-26). HEAT_DATA_END 설정 필요")
    ap.add_argument("--out", type=Path, default=ROOT / "heat_ml/ml/runs")
    a = ap.parse_args()
    check_calendar()
    import pandas as pd
    origins = sorted(set(origin_dates("masked13")) | set(origin_dates("pool40")))
    if a.final2026:
        import pandas as pd
        origins = list(pd.date_range("2026-01-04", "2026-07-26", freq="W-SUN"))
    if a.only:
        origins = [pd.Timestamp(a.only)]
    k, n = map(int, a.shard.split("/"))
    out = a.out / a.model / "s4_lag_fill_lastyear"
    out.mkdir(parents=True, exist_ok=True)
    todo = [o for o in origins[k::n] if not (out / f"ridge_{o.date()}.csv.gz").is_file()]
    if not todo:
        return
    panel = lag_panel("fill_lastyear")
    for origin in todo:
        t0 = time.time()
        pred, future, audit = forecast(panel, origin, a.model)
        assert np.isfinite(pred).all()
        frame = future[KEYS].copy()
        frame["pred"] = pred
        path = out / f"ridge_{origin.date()}.csv.gz"
        tmp = path.with_suffix(".tmp.gz")
        frame.to_csv(tmp, index=False, compression="gzip")
        tmp.replace(path)
        audit["seconds"] = round(time.time() - t0, 1)
        (out / f"ridge_{origin.date()}.json").write_text(json.dumps(audit, default=str))
        print(a.model, origin.date(), audit["seconds"], flush=True)


if __name__ == "__main__":
    main()
