"""검색의 긴 시차(26·39·52주 전) 정보가 13주 앞 떠오름을 더 설명하는지 (보고용, 사후 점검).

예측 시점 o, 검색은 o−1주까지. 시차 L에서:
  s_yoyL  = 검색 13주 합 서울 비중의 1년 전 대비 로그 변화, 끝 주 o−1−L
  gapL    = s_yoyL − 같은 창의 방문(S4) 변화  (방문이 아직 못 따라온 검색 변화)
  negv_yoyL = −(같은 창의 방문 변화)  (검색 없이 방문만으로: gap의 비교 기준)
resid_test: 정답 g에서 최근 4주 변화·13주 모멘텀으로 설명되는 부분을 뺀 잔차와의 순위 상관(시점 평균).
사용: PYTHONPATH=. python3 src/search_v2/lead_long_resid.py V0 V4m
"""
import json
import sys

import numpy as np
import pandas as pd

from heat_ml.search import load_share
from src.search_v2.lead_screen import _yoy, resid_test, setup

LAGS = (0, 13, 26, 39, 52)


def main():
    panel, M = setup()
    res = {}
    for v in sys.argv[1:]:
        S = load_share(f"data/processed/search_v2/dong_share_{v}.csv.gz").reindex(
            index=pd.DatetimeIndex(M.weeks), columns=M.dongs).to_numpy(dtype=float)

        def feats(origin, o):
            f = {}
            for L in LAGS:
                i = o - 1 - L
                if i - 12 - 52 < 0:
                    continue
                s, vv = _yoy(S, i, 13), _yoy(M.C, i, 13)
                f[f"s_yoy{L}"], f[f"gap{L}"], f[f"negv_yoy{L}"] = s, s - vv, -vv
            return pd.DataFrame(f, index=M.dongs)

        df, summ = resid_test(feats, M)
        n = {L: int(df[f"resid_s_yoy{L}"].notna().sum()) if f"resid_s_yoy{L}" in df else 0 for L in LAGS}
        # 판단용: 시점별 값이 0보다 큰 비율
        pos = {c: round(float((df[c].dropna() > 0).mean()), 3) for c in df.columns if c.startswith("resid_")}
        res[v] = {"origins_per_lag": n, "mean": summ, "share_origins_above_0": pos}
        df.to_csv(f"data/processed/search_v2/lead_long_resid_{v}.csv", index=False)
    json.dump(res, open("data/processed/search_v2/lead_long_resid.json", "w"), ensure_ascii=False, indent=1)
    for v, r in res.items():
        print(v, r["origins_per_lag"])
        for L in LAGS:
            for c in (f"resid_s_yoy{L}", f"resid_gap{L}", f"resid_negv_yoy{L}"):
                if c in r["mean"]:
                    print(f"  {c:16s} mean={r['mean'][c]:+.4f}  >0 share={r['share_origins_above_0'][c]}")


if __name__ == "__main__":
    main()
