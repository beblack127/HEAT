"""실험 4 모델 M1~M5 (통계 모델), 공개 시차 fill_lastyear. 2026-12-09 재현.

junhyeok-common의 heat_ml/common/release_lag.py가 필요하다(실험 4 스레드 "상세 2" 조건):
  git checkout origin/junhyeok-common -- heat_ml/common/release_lag.py data/processed/gapfill
  python -m src.gt_types.run_stat_models --shard 0/4

모든 모델은 예측 시점 p에 알던 이력 H(= panel.corrected(p): S4 보정, a(p)까지 공개, 그 뒤 빈 주는 fill_lastyear)만 쓴다.
  M1 ly_level   작년 같은 주(요일 맞춤 52주 전) × 최근 13주 수준 비율 = 챔피언의 섞는 상대 seasonal_aligned_level
  M2 recent13   최근 13주 평균(평평)
  M3 ets_yoy    작년 대비 로그 비율 r_t = log H_t − log H_{t−52}에 감쇠 추세 ETS → F_w = H_{w−52} × exp(r̂_w)
  M4 theta_yoy  같은 r_t에 Theta(계절 조정 없음)
  M5 fourier    log H에 푸리에 항(연 주기, K=3) 회귀 + AR(1) 오차 (SARIMAX)
출력: heat_ml/stat/runs/<모델>/s4_lag_fill_lastyear/ridge_<origin>.csv.gz
  열 origin, unit, week_end, h, y, pred (마지막 열 = 대표 예측), 같은 이름 .json(공개 주, 실패 수)
시점: masked13 ∪ pool40 = 51개. 동: 패널 단위 전체.
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from heat_ml.common.release_lag import check_calendar, last_known_week, lag_panel
from heat_ml.common.run_ridge import origin_dates

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
H = 13
W = pd.Timedelta(weeks=1)
MODELS = ("ly_level", "recent13", "ets_yoy", "theta_yoy", "fourier")
KEYS = ["origin", "unit", "week_end", "h", "y"]


def clean_log(s):
    s = s.where(s > 0)
    return np.log(s).interpolate(limit_direction="both")


def m_recent13(Hh, p, weeks):
    return Hh.loc[p - 12 * W:p].mean()


def yoy(Hh, p):
    L = np.log(Hh.where(Hh > 0))
    r = (L - L.shift(52)).loc[:p]
    return r.dropna(how="all")


def m_ets(r, h):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    x = r.dropna().to_numpy()
    if len(x) < 6:
        return np.full(h, x[-4:].mean() if len(x) else 0.0)
    fit = ExponentialSmoothing(x, trend="add", damped_trend=True, initialization_method="estimated").fit()
    return fit.forecast(h)


def m_theta(r, h):
    from statsmodels.tsa.forecasting.theta import ThetaModel
    x = r.dropna()
    if len(x) < 6:
        return np.full(h, x.iloc[-4:].mean() if len(x) else 0.0)
    x = pd.Series(x.to_numpy(), index=pd.RangeIndex(len(x)))
    return ThetaModel(x, period=1, deseasonalize=False).fit().forecast(h).to_numpy()


def fourier(idx, K=3, period=365.25 / 7):
    t = ((idx - pd.Timestamp("2023-01-01")).days / 7).to_numpy()
    cols = {}
    for k in range(1, K + 1):
        cols[f"s{k}"] = np.sin(2 * np.pi * k * t / period)
        cols[f"c{k}"] = np.cos(2 * np.pi * k * t / period)
    return pd.DataFrame(cols, index=idx)


def m_fourier(logx, weeks):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    y = logx.dropna()
    fit = SARIMAX(y.to_numpy(), exog=fourier(y.index), order=(1, 0, 0), trend="c").fit(disp=False, maxiter=200)
    return np.exp(fit.forecast(len(weeks), exog=fourier(pd.DatetimeIndex(weeks))))


def run_origin(panel, origin):
    future = panel.examples([origin])
    base = future[KEYS + ["seasonal_aligned_level"]].copy()
    hist = panel.corrected(origin)
    hist = hist.loc[:origin]
    weeks = list(pd.date_range(origin + W, origin + H * W, freq="W-SUN"))
    out = {m: {} for m in MODELS}
    fails = {m: 0 for m in MODELS}
    for u in hist.columns:
        s = hist[u]
        if s.dropna().empty:
            continue
        ly = pd.Series({w: s.get(w - 52 * W, np.nan) for w in weeks})
        r = yoy(s.to_frame(), origin)[u]
        out["recent13"][u] = pd.Series(s.loc[origin - 12 * W:origin].mean(), index=weeks)
        for m, f in (("ets_yoy", m_ets), ("theta_yoy", m_theta)):
            try:
                out[m][u] = ly * np.exp(pd.Series(f(r, H), index=weeks))
            except Exception:
                fails[m] += 1
                out[m][u] = ly * np.exp(r.dropna().iloc[-4:].mean())
        try:
            out["fourier"][u] = pd.Series(m_fourier(clean_log(s), weeks), index=weeks)
        except Exception:
            fails["fourier"] += 1
            out["fourier"][u] = out["recent13"][u]
    res = {}
    for m in MODELS:
        if m == "ly_level":
            pred = base.seasonal_aligned_level.to_numpy()
        else:
            P = pd.DataFrame(out[m])                                 # weeks x units
            pred = P.stack().rename("p").reindex(pd.MultiIndex.from_frame(base[["week_end", "unit"]])).to_numpy()
        frame = base[KEYS].copy()
        frame["pred"] = pred
        res[m] = frame
    return res, fails


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--only")
    ap.add_argument("--final2026", action="store_true", help="2026 최종 시험 시점 30개(2026-01-04~07-26). HEAT_DATA_END 설정 필요")
    ap.add_argument("--out", type=Path, default=ROOT / "heat_ml/stat/runs")
    a = ap.parse_args()
    check_calendar()
    origins = sorted(set(origin_dates("masked13")) | set(origin_dates("pool40")))
    if a.final2026:
        import pandas as pd
        origins = list(pd.date_range("2026-01-04", "2026-07-26", freq="W-SUN"))
    if a.only:
        origins = [pd.Timestamp(a.only)]
    k, n = map(int, a.shard.split("/"))
    dirs = {m: a.out / m / "s4_lag_fill_lastyear" for m in MODELS}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    todo = [o for o in origins[k::n] if not all((dirs[m] / f"ridge_{o.date()}.csv.gz").is_file() for m in MODELS)]
    if not todo:
        return
    panel = lag_panel("fill_lastyear")
    for origin in todo:
        t0 = time.time()
        res, fails = run_origin(panel, origin)
        for m, frame in res.items():
            assert np.isfinite(frame.pred).all(), (m, origin)
            path = dirs[m] / f"ridge_{origin.date()}.csv.gz"
            tmp = path.with_suffix(".tmp.gz")
            frame.to_csv(tmp, index=False, compression="gzip")
            tmp.replace(path)
            (dirs[m] / f"ridge_{origin.date()}.json").write_text(json.dumps(
                {"model": m, "origin": str(origin.date()), "known_week": str(last_known_week(origin).date()),
                 "fails": fails[m], "units": int(frame.unit.nunique())}))
        print(origin.date(), round(time.time() - t0, 1), fails, flush=True)


if __name__ == "__main__":
    main()
