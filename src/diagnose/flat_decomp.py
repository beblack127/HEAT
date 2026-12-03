"""챔피언 오차를 '13주 평균 수준이 틀림' vs '13주 안 모양이 틀림'으로 나누고, 13주 안 추세(기울기)를 맞히는지 본다. 보고용."""
import glob

import numpy as np
import pandas as pd

from heat_dl.s4 import Masked, S4Panel

C = "ridge|base_lag0_aligned+holiday+festival_sens+semester+semester_amp|blend_aligned_level"


def main():
    panel = S4Panel(); M = Masked(panel)
    widx = {w: i for i, w in enumerate(pd.DatetimeIndex(M.weeks))}
    keep = set(M.kdongs)
    lv, sh, sl = [], [], []
    for f in sorted(glob.glob("heat_ml/common/runs/s4/ridge_*.csv.gz")):
        d = pd.read_csv(f, dtype={"unit": str}, parse_dates=["origin"])
        o = widx[d.origin.iloc[0]]
        c = ~M.mask[o + 1:o + 14]
        if c.sum() < 10:
            continue
        d = d[d.unit.isin(keep)].sort_values(["unit", "h"])
        n = d.unit.nunique()
        y = np.log(d.y.to_numpy().reshape(n, 13))[:, c]
        p = np.log(d[C].to_numpy().reshape(n, 13))[:, c]
        e = y - p
        lv.append((e.mean(1) ** 2).sum()); sh.append(((e - e.mean(1, keepdims=True)) ** 2).sum())
        h = np.arange(13)[c] - np.arange(13)[c].mean()
        sl.append(np.column_stack([(y * h).sum(1) / (h ** 2).sum(), (p * h).sum(1) / (h ** 2).sum()]))
    L, S = sum(lv), sum(sh)
    print(f"로그 제곱오차 중 13주 평균 수준 몫 {L / (L + S):.0%}, 13주 안 모양 몫 {S / (L + S):.0%}")
    s = np.vstack(sl)
    b = np.polyfit(s[:, 1], s[:, 0], 1)[0]
    print(f"13주 안 기울기(주당 로그): 실제 sd {s[:, 0].std():.4f}, 예측 sd {s[:, 1].std():.4f}, 상관 {np.corrcoef(s[:, 0], s[:, 1])[0, 1]:.2f}, 실제~예측 기울기 {b:.2f}")
    big = np.abs(s[:, 0]) > np.quantile(np.abs(s[:, 0]), 0.9)
    print(f"실제 기울기 상위 10% 동: 예측이 같은 방향인 비율 {(np.sign(s[big, 0]) == np.sign(s[big, 1])).mean():.0%}, 예측 기울기 크기 / 실제 {np.median(np.abs(s[big, 1]) / np.abs(s[big, 0])):.2f}")


if __name__ == "__main__":
    main()
