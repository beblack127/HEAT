import numpy as np, pandas as pd
from heat_dl.s4 import Masked, S4Panel, topk
M = Masked(S4Panel()); W = pd.DatetimeIndex(M.weeks); widx = {w: i for i, w in enumerate(W)}
pk = pd.read_csv("data/processed/diagnose_peaks.csv", dtype={"unit": str}, parse_dates=["week"])
col = {d: j for j, d in enumerate(M.dongs)}
C2 = M.W.copy()
for w, u in zip(pk.week, pk.unit):
    t = widx[w]; j = col[u]
    nb = [q for q in list(range(t - 4, t)) + list(range(t + 1, t + 5)) if not M.mask[q] and q < M.n]
    C2[t, j] = np.exp(np.nanmedian(np.log(M.W[nb, j])))
orig = M.W
tot = drop = 0; changed_origins = 0
for o in M.origins(13):
    g, _ = M.truth(o, 13); t1 = topk(g)
    M.W = C2; g2, _ = M.truth(o, 13); M.W = orig
    t2 = topk(g2)
    tot += len(t1); drop += len(t1 - t2); changed_origins += (t1 != t2)
print(f"정답 상위 10% 자리 {tot}개 중 튄 주를 지우면 바뀌는 자리 {drop}개 ({100*drop/tot:.1f}%), 바뀌는 시점 {changed_origins}/34")
