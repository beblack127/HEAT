"""2025-09 생활이동 원천 변경 점검 (재현, 2026-12-04, 보고용). 2025-12까지만 읽는다(2026 자료는 읽지 않음).

1. 서울 전체: 생활이동(20~39세, 목적 4+5+7) 월 합계 / 지하철 하차 월 합계 비율
2. 동별: 연속 두 달 동별 서울 비중 변화 — 비중이 20%(30%) 넘게 바뀐 동 수, 동 순위 상관 (규모 하위 25% 제외)
출력: data/processed/diagnose_source_change.json
"""
import glob
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

LAST = "202512"


def main():
    fs = [f for f in sorted(glob.glob("data/raw/mobility/mob_*.parquet")) if f[-14:-8] <= LAST]
    m = pd.concat([pd.read_parquet(f) for f in fs])
    m = m[m.purpose.isin([4, 5, 7])]
    m["ym"] = m.date.dt.to_period("M")
    t = m.groupby(["ym", "dong_code8"]).y2030.sum().unstack()
    s = pd.read_parquet("data/raw/subway/subway_daily.parquet")
    s = s[s.date <= "2025-12-31"]
    sub = s.groupby(s.date.dt.to_period("M")).alight.sum()
    ratio = (t.sum(axis=1) / sub).dropna()
    sh = np.log(t.div(t.sum(axis=1), axis=0))
    big = t.loc["2025-07"] > t.loc["2025-07"].quantile(0.25)
    months = [p for p in sh.index if p >= pd.Period("2024-05")]
    steps = {}
    for a, b in zip(months[:-1], months[1:]):
        d = (sh.loc[b] - sh.loc[a])[big]
        ok = np.isfinite(d)
        steps[f"{a}->{b}"] = {"dongs_over_20pct": int((abs(d[ok]) > np.log(1.2)).sum()), "dongs_over_30pct": int((abs(d[ok]) > np.log(1.3)).sum()),
                              "rank_corr": round(float(spearmanr(sh.loc[a][big][ok], sh.loc[b][big][ok])[0]), 4)}
    d = (sh.loc["2025-09"] - sh.loc["2025-08"])[big].dropna().sort_values()
    out = {"seoul_mobility_to_subway_ratio": {str(k): round(float(v), 3) for k, v in ratio.loc["2024-06":].items()},
           "month_to_month_dong_share_change": steps,
           "2025-09_step_dongs_over_20pct": {k: round(float(np.exp(v) - 1), 3) for k, v in d[abs(d) > np.log(1.2)].items()}}
    json.dump(out, open("data/processed/diagnose_source_change.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(out["month_to_month_dong_share_change"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
