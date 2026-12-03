"""선행 신호 점검 도구 (보고용, 판정 아님). 검색·개업·업종 구성 등 '주 × 동' 신호에 같이 쓴다.

leadlag(sig): 주 t마다 규모 하한 318개 동 사이 순위 상관
  a) 신호 변화(t−k)  ↔ 방문 변화(t)
  b) 방문 변화(t−k)  ↔ 방문 변화(t)          (방문 자체의 지속성: 비교 기준)
  c) a에서 방문 변화(t−k)를 뺀 부분 순위 상관   (신호가 과거 방문 너머로 더 알려주는가)
  변화 = w주 합 서울 비중의 1년 전 대비 로그 변화. 방문은 S4 보정. 방문 쪽 창은 이상 구간이 아닌 주만.
resid_test(feat_fn): 13주 마스킹 시점마다 정답 떠오름 g에서 최근 4주 변화·13주 모멘텀으로 설명되는 부분을 뺀 잔차와
  각 피처의 순위 상관(시점 평균). screen.py와 같은 정의.
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from heat_dl.s4 import Masked, S4Panel, spearman

START = pd.Timestamp("2023-01-01")


def _sp(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    return spearman(x[m], y[m]) if m.sum() >= 30 else np.nan


def _yoy(X, i, w):
    a, b = np.nansum(X[i - w + 1:i + 1], 0), np.nansum(X[i - w + 1 - 52:i + 1 - 52], 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.log(a / a.sum()) - np.log(b / b.sum())
    r[~np.isfinite(r)] = np.nan
    return r


def _partial(x, y, z):
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if m.sum() < 30:
        return np.nan
    rx, ry, rz = (rankdata(v[m]) for v in (x, y, z))
    Z = np.column_stack([np.ones(m.sum()), rz])
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    return float(np.corrcoef(ex, ey)[0, 1])


def setup():
    panel = S4Panel()
    return panel, Masked(panel)


def leadlag(sig, M, ks=(0, 1, 2, 4, 8, 13, 26, 39, 52), w=4, strict=False):
    """sig: week_end × unit (M.weeks로 맞춤). 반환: k별 평균 상관과 사용 주 수.
    strict=True: 방문 창이 이상 구간·그 1년 뒤에 걸치면 뺀다. False: S4 보정 방문을 모든 주에 쓴다."""
    S = sig.reindex(index=pd.DatetimeIndex(M.weeks), columns=M.dongs).to_numpy(dtype=float)
    V = M.C
    keep = M.keep
    clean = lambda i: i - w + 1 - 52 >= 0 and (not strict or all(M.ok[j] for j in range(i - w + 1, i + 1)))
    out = {}
    for k in ks:
        a, b, c = [], [], []
        for i in range(M.n):
            if M.weeks[i] < START or i - k - w + 1 - 52 < 0 or not (clean(i) and clean(i - k)):
                continue
            s, v, vp = _yoy(S, i - k, w)[keep], _yoy(V, i, w)[keep], _yoy(V, i - k, w)[keep]
            a.append(_sp(s, v))
            if k > 0:
                b.append(_sp(vp, v)); c.append(_partial(s, v, vp))
        out[k] = {"weeks": len(a), "signal_vs_visit": _r(a), "visit_own_lag": _r(b), "partial_given_past_visit": _r(c)}
    return out


def _r(x):
    x = [v for v in x if np.isfinite(v)]
    return round(float(np.mean(x)), 4) if x else None


def resid_test(feat_fn, M, h=13):
    """feat_fn(origin, o) -> DataFrame(index=dong, columns=features), 예측 시점에 알 수 있던 값만."""
    rows = []
    for o in M.origins(h):
        origin = M.weeks[o]
        y, _ = M.truth(o, h)
        base = M.baselines(o, h)
        ok = np.array([d not in M.transfer_affected(o, h) for d in M.kdongs])
        X = np.column_stack([np.ones(ok.sum()), base["change_4w(최근 4주 변화)"][ok], base["momentum(13주 변화)"][ok]])
        yy = y[ok]
        b, *_ = np.linalg.lstsq(X, yy, rcond=None)
        r = yy - X @ b
        f = feat_fn(origin, o).reindex(M.kdongs)
        row = {"origin": origin}
        for c in f.columns:
            row[f"resid_{c}"] = _sp(f[c].to_numpy(dtype=float)[ok], r)
            row[f"raw_{c}"] = _sp(f[c].to_numpy(dtype=float)[ok], yy)
        rows.append(row)
    df = pd.DataFrame(rows)
    summ = {c: round(float(df[c].mean()), 4) for c in df.columns if c != "origin"}
    return df, summ
