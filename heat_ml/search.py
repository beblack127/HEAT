"""검색 피처 (재현, search_v2). config/search_plan.yaml 'features' 그대로.

예측 시점 o(일요일) 기준, 검색은 o − 7일까지 끝난 주만 쓴다(공개 시차 1주).
  s_level   최근 13주 검색 서울 비중 평균의 로그
  s_g4      최근 4주 검색 비중 평균 / 52주 전 같은 4주 (로그)
  s_slope13 최근 13주 로그 검색 비중의 기울기(주당)
  s_surge   (최근 4주 로그 비중 평균 − 그 전 26주 평균) / 그 26주 표준편차
  s_gap     s_g4 − 방문 비중의 같은 4주 로그 변화(o까지, 패널 보정 그대로)
시점마다 단위 사이에서 표준화한다(그 시점 값만 사용). 검색이 없는 단위는 NaN(모델 쪽에서 중앙값 + 결측 표시).
사용: panel = with_mixins(panel, ..., SearchMixin); panel.search_share = <week_end × unit 서울 비중>
조건 문자열에 "+s_level+s_g4+s_slope13+s_surge+s_gap" 를 붙인다(이름이 열 이름 그대로 쓰인다).
"""

import numpy as np
import pandas as pd

from .data import WEEK

SEARCH_COLUMNS = ("s_level", "s_g4", "s_slope13", "s_surge", "s_gap")
LAG = 1          # 주
LOG_FLOOR = 1e-6


def load_share(path, permute_seed=None, permute_units=None):
    """dong_share_<버전>.csv.gz -> week_end × unit. permute_*: 위약(단위 사이 무작위 배정, 모든 시점 같은 배정)."""
    s = pd.read_csv(path, dtype={"unit": str}, parse_dates=["week_end"])
    wide = s.pivot(index="week_end", columns="unit", values="share")
    if permute_seed is not None:
        units = [u for u in (permute_units if permute_units is not None else wide.columns) if u in wide.columns]
        shuffled = np.random.default_rng(permute_seed).permutation(units)
        wide = wide.rename(columns=dict(zip(units, shuffled)))
    return wide


def _z(x):
    x = pd.Series(x, dtype=float)
    sd = x.std()
    return (x - x.mean()) / sd if sd and np.isfinite(sd) else x * np.nan


def search_features(share, history, origin):
    """share: week_end × unit 검색 비중, history: 보정된 방문(o까지). 반환: unit × SEARCH_COLUMNS (표준화 전 원값과 함께)."""
    last = origin - LAG * WEEK
    s = share.loc[:last]
    if s.empty or s.index[-1] != last:
        raise ValueError(f"search series must reach {last.date()} (have {s.index[-1].date() if len(s) else None})")
    log = np.log(s.clip(lower=LOG_FLOOR))
    w4, w13, w26 = log.iloc[-4:], log.iloc[-13:], log.iloc[-30:-4]
    prior4 = log.reindex(w4.index - 52 * WEEK)
    out = pd.DataFrame(index=share.columns)
    out["s_level"] = np.log(s.iloc[-13:].mean().clip(lower=LOG_FLOOR))
    out["s_g4"] = np.log(s.iloc[-4:].mean().clip(lower=LOG_FLOOR)) - np.log(np.exp(prior4).mean().clip(lower=LOG_FLOOR))
    t = np.arange(13) - 6.0
    out["s_slope13"] = (w13.mul(t, axis=0).sum() / (t ** 2).sum())
    out["s_surge"] = (w4.mean() - w26.mean()) / w26.std().replace(0, np.nan)
    visit = history.div(history.sum(axis=1), axis=0)
    v4 = visit.loc[:origin].iloc[-4:].mean()
    v4p = visit.reindex(visit.loc[:origin].index[-4:] - 52 * WEEK).mean()
    out["s_gap"] = out.s_g4 - (np.log(v4.clip(lower=LOG_FLOOR)) - np.log(v4p.clip(lower=LOG_FLOOR))).reindex(out.index)
    raw = out.copy()
    for c in SEARCH_COLUMNS:
        out[c] = _z(out[c]).to_numpy()
    out.attrs["last_search_week"] = last
    return out, raw


class SearchMixin:
    """Panel.examples에 검색 열을 붙인다. panel.search_share가 있어야 한다."""

    def examples(self, origins, label_cutoff=None):
        frames = []
        self.search_lag_log = getattr(self, "search_lag_log", {})
        for origin in origins:
            frame = super().examples([origin], label_cutoff)
            if frame.empty:
                frames.append(frame)
                continue
            feats, _ = search_features(self.search_share, self.corrected(origin), origin)
            last = feats.attrs["last_search_week"]
            assert last <= origin - 7 * pd.Timedelta(days=1), "search lag violated"
            self.search_lag_log[origin] = last
            sub = feats.reindex(frame.unit)
            for c in SEARCH_COLUMNS:
                frame[c] = sub[c].to_numpy()
            frames.append(frame)
        return pd.concat(frames, ignore_index=True)
