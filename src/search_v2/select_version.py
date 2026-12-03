"""버전 선택 (config/search_plan.yaml version_selection). 시험 시점을 보지 않는다.

주 t (2024-01-07 ~ 2024-06-30)마다 규모 하한 318개 동 사이 순위 상관:
  검색 비중 13주 평균(t−12..t)의 1년 전 대비 로그 변화  vs  S4 방문 비중의 같은 변화
주 평균이 가장 높은 버전. 차이 < 0.01이면 단순한 쪽(V0 < V2a < V2b < V3).
사용: python3 -m src.search_v2.select_version  (저장소 루트, heat_dl 사용)
     python3 -m src.search_v2.select_version V4 V4m V4a  -> 사전 등록 버전 + 추가 버전 비교(사후 민감도, version_selection_posthoc.json)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from heat_dl.s4 import Masked, S4Panel, spearman

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "data/processed/search_v2"
ORDER = ["V0", "V2a", "V2b", "V3"]
WIN = ("2024-01-07", "2024-06-30")


def yoy13(wide, t, weeks):
    i = weeks.get_loc(t)
    cur, pri = weeks[i - 12:i + 1], weeks[i - 12 - 52:i + 1 - 52]
    a, b = wide.reindex(cur).sum(), wide.reindex(pri).sum()
    return np.log(a / a.sum()) - np.log(b / b.sum())


def main():
    panel = S4Panel()
    m = Masked(panel)
    keep = list(m.kdongs)
    visit = panel.s4.loc[m.weeks, m.dongs]
    weeks = pd.DatetimeIndex(m.weeks)
    win = [w for w in weeks if pd.Timestamp(WIN[0]) <= w <= pd.Timestamp(WIN[1])]
    res = {}
    extra = sys.argv[1:]
    for v in ORDER + extra:
        f = D / f"dong_share_{v}.csv.gz"
        if not f.exists():
            continue
        s = pd.read_csv(f, dtype={"unit": str}, parse_dates=["week_end"]).pivot(index="week_end", columns="unit", values="share")
        s = s.reindex(columns=m.dongs)
        sw = pd.DatetimeIndex(s.index)
        rs = []
        for t in win:
            a = yoy13(s, t, sw).reindex(keep).to_numpy()
            b = yoy13(visit, t, weeks).reindex(keep).to_numpy()
            rs.append(spearman(a, b))
        res[v] = {"mean_spearman": round(float(np.nanmean(rs)), 4), "weeks": len(rs),
                  "dongs_with_search": int(s.reindex(columns=keep).notna().all().sum())}
    if extra:
        out = {"window": WIN, "results": res, "note": "post-hoc sensitivity; pre-registered choice stays in version_selection.json"}
        json.dump(out, open(D / "version_selection_posthoc.json", "w"), ensure_ascii=False, indent=1)
        print(json.dumps(out, ensure_ascii=False, indent=1))
        return
    avail = [v for v in ORDER if v in res]
    best = max(avail, key=lambda v: res[v]["mean_spearman"])
    chosen = next(v for v in avail if res[best]["mean_spearman"] - res[v]["mean_spearman"] < 0.01)
    out = {"window": WIN, "results": res, "best": best, "chosen": chosen,
           "complete": avail == ORDER, "rule": "highest; ties within 0.01 go to the simpler version"}
    json.dump(out, open(D / ("version_selection.json" if avail == ORDER else "version_selection_partial.json"), "w"),
              ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
