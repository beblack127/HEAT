"""평평한 경로를 펴면 좋아지는지 (학습 없이, 기존 예측 재조합). 보고용.
log 예측 = 챔피언 13주 평균 수준 + k × (작년 경로 − 작년 평균) + m × (ridge 경로 − ridge 평균)
champion ≈ k=0.5, m=0.5. k, m은 앞쪽 시점(목표 끝 < 2024-10-27)에서 고르고 나머지에서 보고. WAPE는 이상 구간 주 제외.
또 '실제 경로 편차 ~ 작년 경로 편차' 기울기(얼마나 믿을 만한가)를 직전 변동성 5분위별로 본다.
"""
import glob

import numpy as np
import pandas as pd

from heat_dl.s4 import Masked, S4Panel

C = "ridge|base_lag0_aligned+holiday+festival_sens+semester+semester_amp"
CUT = pd.Timestamp("2024-10-27")


def main():
    panel = S4Panel(); M = Masked(panel)
    widx = {w: i for i, w in enumerate(pd.DatetimeIndex(M.weeks))}
    dcol = {d: j for j, d in enumerate(M.dongs)}
    keep = set(M.kdongs)
    recs = []
    for f in sorted(glob.glob("heat_ml/common/runs/s4/ridge_*.csv.gz")):
        d = pd.read_csv(f, dtype={"unit": str}, parse_dates=["origin", "week_end"])
        o = widx[d.origin.iloc[0]]
        t = np.arange(o + 1, o + 14)
        d = d[d.unit.isin(keep)].sort_values(["unit", "h"])
        n = d.unit.nunique()
        Y = d.y.to_numpy().reshape(n, 13)
        R = np.log(d[f"{C}|standalone"].to_numpy().reshape(n, 13))
        S = np.log(d["seasonal_aligned_level"].to_numpy().reshape(n, 13))
        P = np.log(d[f"{C}|blend_aligned_level"].to_numpy().reshape(n, 13))
        pre = np.array([np.nanstd(np.log(M.C[o - 12:o + 1, dcol[u]])) for u in d.unit.unique()])
        recs.append(dict(origin=d.origin.iloc[0], end=M.weeks[o + 13], Y=Y, R=R, S=S, P=P, clean=~M.mask[t], pre=pre))
    # 1) 작년 경로를 얼마나 믿을 만한가: 실제 편차 ~ 작년 편차 기울기
    allpre = np.concatenate([r["pre"] for r in recs]); qs = np.quantile(allpre, [0.2, 0.4, 0.6, 0.8])
    xs, ys, rs, qq = [], [], [], []
    for r in recs:
        c = r["clean"]
        if c.sum() < 10:
            continue
        ly = np.log(r["Y"][:, c]); s = r["S"][:, c]; rr = r["R"][:, c]
        xs.append((s - s.mean(1, keepdims=True)).ravel()); ys.append((ly - ly.mean(1, keepdims=True)).ravel())
        rs.append((rr - rr.mean(1, keepdims=True)).ravel()); qq.append(np.repeat(np.searchsorted(qs, r["pre"]), c.sum()))
    x, y, z, q = map(np.concatenate, (xs, ys, rs, qq))
    print("실제 경로 편차를 [작년 편차, ridge 편차]로 회귀한 기울기 (직전 변동성 5분위)")
    for k in range(5):
        m = q == k
        b, *_ = np.linalg.lstsq(np.column_stack([x[m], z[m]]), y[m], rcond=None)
        print(f"  {k + 1}분위: 작년 {b[0]:.2f}, ridge {b[1]:.2f}   (챔피언은 둘 다 0.5)")
    b, *_ = np.linalg.lstsq(np.column_stack([x, z]), y, rcond=None)
    print(f"  전체 : 작년 {b[0]:.2f}, ridge {b[1]:.2f}")
    # 2) k, m 격자: WAPE
    grid = [(k, m) for k in np.round(np.arange(0, 1.01, 0.1), 1) for m in np.round(np.arange(0, 1.51, 0.25), 2)]
    def wape(r, k, m):
        lvl = r["P"].mean(1, keepdims=True)
        p = np.exp(lvl + k * (r["S"] - r["S"].mean(1, keepdims=True)) + m * (r["R"] - r["R"].mean(1, keepdims=True)))
        c = r["clean"]
        return 100 * np.abs(r["Y"][:, c] - p[:, c]).sum() / r["Y"][:, c].sum()
    rows = [{"origin": r["origin"], "early": r["end"] < CUT, "k": k, "m": m, "wape": wape(r, k, m),
             "champ": 100 * np.abs(r["Y"][:, r["clean"]] - np.exp(r["P"][:, r["clean"]])).sum() / r["Y"][:, r["clean"]].sum()}
            for r in recs if r["clean"].sum() >= 4 for k, m in grid]
    g = pd.DataFrame(rows)
    tr = g[g.early].groupby(["k", "m"]).wape.mean()
    k, m = tr.idxmin()
    te = g[~g.early]
    a = te[(te.k == k) & (te.m == m)].set_index("origin")
    b5 = te[(te.k == 0.5) & (te.m == 0.5)].set_index("origin")
    print(f"\n앞쪽 시점에서 고른 k={k}, m={m}")
    print(f"  나머지 {len(a)}개 시점 WAPE: 챔피언 {a.champ.mean():.3f}, 같은 수준+경로 재조합(0.5,0.5) {b5.wape.mean():.3f}, 고른 값 {a.wape.mean():.3f}")
    print(f"  나음/나쁨 시점: {(a.wape < a.champ - 1e-9).sum()}/{(a.wape > a.champ + 1e-9).sum()}")
    print("  k만 바꿀 때(m=0.5) 나머지 시점 WAPE:", {kk: round(te[(te.k == kk) & (te.m == 0.5)].wape.mean(), 3) for kk in (0, 0.3, 0.5, 0.7, 1.0)})
    g.to_csv("data/processed/diagnose_flat_fix.csv", index=False)


if __name__ == "__main__":
    main()
