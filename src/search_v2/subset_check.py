"""핫플 동 부분 집합 점검 (search_plan subsets, 보고용).
핫플 동 = 서울시 주요 121장소 중 상권·관광 성격(발달상권·관광특구 등) 장소가 걸친 동(places_links.csv, 장소 영역 10% 이상).
값: 정답 상위 10% 중 핫플 동만 놓고, 예측 상위 10%가 몇 개를 맞혔는지(재현율). S4 보정, 집계 이동 동 제외.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from heat_dl.s4 import Masked, S4Panel, topk
from heat_ml.common.score_rule import COND, load_runs, mat
from src.search_v2.score_search import CAND_COL, CHAMP_COL


def main():
    panel = S4Panel(); M = Masked(panel); units = list(panel.units)
    jcols = [units.index(d) for d in M.dongs]
    pl = pd.read_csv("data/processed/search_v2/places_links.csv", dtype={"dong_code8": str})
    sets = {"121장소 전체": set(pl.dong_code8),
            "상권·관광 장소": set(pl[pl.CATEGORY.astype(str).str.contains("상권|관광")].dong_code8)}
    runs = {"champion": (load_runs(Path("heat_ml/common/runs/s4")), CHAMP_COL),
            "V0": (load_runs(Path("runs/search_v2/V0/s4")), CAND_COL),
            "V0_placebo": (load_runs(Path("runs/search_v2/V0_placebo/s4")), CAND_COL),
            "V4m": (load_runs(Path("runs/search_v2/V4m/s4")), CAND_COL)}
    rows = []
    for o in M.origins(13):
        origin = M.weeks[o]
        g, _ = M.truth(o, 13)
        km = ~np.isin(M.kdongs, list(M.transfer_affected(o, 13)))
        kd = M.kdongs[km]
        tt = topk(g[km])
        for name, (R, col) in runs.items():
            if origin not in R:
                continue
            p = M.predicted_change(o, 13, mat(R[origin], col, units)[:, jcols])[km]
            pt = topk(p)
            for sname, S in sets.items():
                idx = {i for i in tt if kd[i] in S}
                rows.append({"origin": origin, "model": name, "subset": sname, "n_true": len(idx), "hit": len(idx & pt)})
    df = pd.DataFrame(rows)
    out = df.groupby(["subset", "model"]).agg(true=("n_true", "sum"), hit=("hit", "sum")).assign(recall=lambda x: (x.hit / x.true).round(3))
    print(out.to_string())
    out.reset_index().to_csv("reports/search_v2/subset_hotplace_recall.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
