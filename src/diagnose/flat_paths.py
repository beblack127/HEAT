"""챔피언 예측이 13주 동안 '직선(평평)'인지 점검 (재현, 2026-12-04, 보고용).

시점 × 동마다 목표 13주 경로(로그)를 보고:
  sd_*      13주 안 로그 값의 표준편차 (경로가 얼마나 움직이나)
  flat      sd_예측 / sd_실제   (1보다 작으면 실제보다 평평)
  shape     평균을 뺀 예측 경로와 실제 경로의 상관 (모양이 맞나)
  pre_sd    시점 직전 13주 실제(보정) 로그 표준편차 (직전이 평이했나)
  ly_sd     작년 같은 13주(정렬된 작년 값) 로그 표준편차
구성 요소: ridge 단독, 작년 같은 주(정렬·수준 맞춤), 챔피언 = 둘의 평균.
목표 창에 이상 구간 주가 3주 넘게 있으면 뺀다. 규모 하한 318개 동, S4.
"""
import glob
import json

import numpy as np
import pandas as pd

from heat_dl.s4 import Masked, S4Panel

C = "ridge|base_lag0_aligned+holiday+festival_sens+semester+semester_amp"
COLS = {"ridge": f"{C}|standalone", "lastyear": "seasonal_aligned_level", "champion": f"{C}|blend_aligned_level"}


def main():
    panel = S4Panel(); M = Masked(panel)
    widx = {w: i for i, w in enumerate(pd.DatetimeIndex(M.weeks))}
    keep = set(M.kdongs)
    dcol = {d: j for j, d in enumerate(M.dongs)}
    rows = []
    for f in sorted(glob.glob("heat_ml/common/runs/s4/ridge_*.csv.gz")):
        d = pd.read_csv(f, dtype={"unit": str}, parse_dates=["origin", "week_end"])
        o = widx[d.origin.iloc[0]]
        t = np.arange(o + 1, o + 14)
        if M.mask[t].sum() > 3:
            continue
        clean = ~M.mask[t]
        for u, g in d.groupby("unit"):
            if u not in keep:
                continue
            g = g.sort_values("h")
            y = np.log(g.y.to_numpy())[clean]
            if not np.isfinite(y).all() or y.std() == 0:
                continue
            r = {"origin": d.origin.iloc[0], "unit": u, "sd_actual": y.std()}
            for k, c in COLS.items():
                p = np.log(g[c].to_numpy())[clean]
                r[f"sd_{k}"] = p.std()
                r[f"shape_{k}"] = np.corrcoef(p - p.mean(), y - y.mean())[0, 1] if p.std() > 0 else np.nan
            hist = np.log(M.C[o - 12:o + 1, dcol[u]])
            r["pre_sd"] = np.nanstd(hist)
            rows.append(r)
    df = pd.DataFrame(rows)
    for k in COLS:
        df[f"flat_{k}"] = df[f"sd_{k}"] / df.sd_actual
    df["pre_q"] = pd.qcut(df.pre_sd, 5, labels=["1(가장 평이)", "2", "3", "4", "5(가장 출렁)"])
    summ = {"series": len(df), "origins": int(df.origin.nunique()),
            "median": {c: round(float(df[c].median()), 3) for c in df.columns if c.startswith(("flat_", "shape_", "sd_"))}}
    byq = df.groupby("pre_q", observed=True)[["sd_actual", "sd_ridge", "sd_lastyear", "sd_champion", "flat_champion", "flat_ridge",
                                              "shape_champion", "shape_ridge", "shape_lastyear"]].median().round(3)
    df.to_csv("data/processed/diagnose_flat_paths.csv", index=False)
    json.dump(summ, open("data/processed/diagnose_flat_paths.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(summ, ensure_ascii=False, indent=1))
    pd.set_option("display.width", 220); print(byq.to_string())


if __name__ == "__main__":
    main()
