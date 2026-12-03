"""신규 역 개통이 '떠오름'으로 이어졌는지, 챔피언이 그걸 놓쳤는지 (보고용, 사후 점검).

사건 (출처는 reports/search_v2/LEADING_SIGNALS 참고): 개통일 이후 시작하는 목표 창(1년 안)만 본다.
  수서역 GTX-A 2024-03-30, 암사역사공원역(8호선 별내선) 2024-08-10, 서울역·연신내역 GTX-A 2024-12-28
동: 역 좌표가 들어 있는 행정동. 값: 318개 동 중 정답 떠오름 순위 백분위, 챔피언 예측 순위 백분위(높을수록 위).
"""
import json

import geopandas as gpd
import numpy as np
import pandas as pd

from heat_dl.s4 import Masked, S4Panel
from heat_ml.common.score_rule import COND, load_runs, mat

EVENTS = [("수서", "2024-03-30"), ("암사역사공원", "2024-08-10"), ("서울역", "2024-12-28"), ("연신내", "2024-12-28")]


def pct(v, i):
    return float((v < v[i]).mean())


def main():
    panel = S4Panel(); M = Masked(panel); units = list(panel.units)
    jcols = [units.index(d) for d in M.dongs]
    champ = load_runs(__import__("pathlib").Path("heat_ml/common/runs/s4"))
    st = gpd.read_parquet("build/search_v2/out/geo/stations.parquet")
    d = gpd.read_parquet("build/search_v2/out/geo/dongs.parquet")
    j = gpd.sjoin(st, d, predicate="within").set_index("main")
    rows = []
    for name, day in EVENTS:
        code = j.loc[name, "dong_code8"] if name in j.index else None
        if code is None or code not in list(M.kdongs):
            rows.append({"event": name, "date": day, "dong": None, "note": "역 동이 규모 하한 318개 동 밖이거나 없음"}); continue
        i = list(M.kdongs).index(code)
        for o in M.origins(13):
            if not (pd.Timestamp(day) <= M.weeks[o] <= pd.Timestamp(day) + pd.Timedelta(days=365)):
                continue
            g, _ = M.truth(o, 13)
            r = {"event": name, "date": day, "dong": j.loc[name, "dong_name"], "origin": str(M.weeks[o].date()), "truth_pct": round(pct(g, i), 3),
                 "truth_top10": bool(pct(g, i) >= 0.9)}
            if M.weeks[o] in champ:
                p = M.predicted_change(o, 13, mat(champ[M.weeks[o]], f"{COND}|blend_aligned_level", units)[:, jcols])
                r["champion_pct"] = round(pct(p, i), 3)
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv("data/processed/search_v2/event_check.csv", index=False)
    s = df.dropna(subset=["truth_pct"]).groupby(["event", "dong"]).agg(origins=("origin", "size"), truth_pct=("truth_pct", "mean"),
                                                                        top10=("truth_top10", "mean"), champion_pct=("champion_pct", "mean"))
    print(df[df.truth_pct.isna()] if "truth_pct" in df else "")
    print(s.round(3).to_string())


if __name__ == "__main__":
    main()
