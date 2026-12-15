"""Diagnostic (after the TFT result, not part of the judgement): why TFT trails ridge on emerging.
Per origin (34 masked origins, S4): Seoul-total bias, per-dong 13-week level error, spread of predicted vs true share
change, rank correlations with truth / ridge / the recent 4-week change vs a year earlier (yo4), seed agreement.
Usage: python src/attn/diagnose_tft.py <codex_root> <ridge_runs_s4_dir>   (run from the HEAT root)
"""
import glob, math, os, sys
from datetime import timedelta
import numpy as np, pandas as pd
sys.path.insert(0, "src/gt_refine"); import panel as P
ROOT, RID = sys.argv[1], sys.argv[2]
COL = "ridge|base_lag0_aligned+holiday+festival_sens+semester+semester_amp|blend_aligned_level"
weeks, dongs, W, C = P.load_weekly_extended(ROOT); n=len(weeks); LAG=52; H=13
keep = P.size_floor(weeks, W); KD=np.array(dongs)[keep]; mask=P.anomaly_mask(weeks)
ok = np.array([not mask[t] and (t < LAG or not mask[t-LAG]) for t in range(n)]); TR=P.load_transfers()
lsh = lambda X, r: np.log(X[r].sum(0)/X[r].sum())
seeds = [pd.read_csv(f, dtype={"unique_id": str}) for f in sorted(glob.glob("runs_attn_gpu/runs/s4/tft_seed*.csv"))]
piv = lambda d, o: d[d.origin == str(weeks[o])].pivot(index="ds", columns="unique_id", values="q50")
rows=[]
for o in range(12+LAG, n-H):
    S=[t for t in range(o+1,o+H+1) if ok[t]]
    f=os.path.join(RID, f"ridge_{weeks[o]+timedelta(days=6)}.csv.gz")
    if len(S)<7 or not os.path.exists(f): continue
    km=~np.isin(KD, list(P.transfer_affected(weeks,o,H,TR)))
    ix=[str(weeks[t]) for t in S]
    gt=(lsh(W,S)-lsh(W,[t-LAG for t in S]))[keep][km]
    base=lsh(W,[t-LAG for t in S])
    def chg(m):
        s=m.reindex(index=ix, columns=dongs).to_numpy(float).sum(0); return (np.log(s/s.sum())-base)[keep][km], s
    T=[chg(piv(d,o)) for d in seeds]; tm=np.mean([t[0] for t in T],0)
    r=pd.read_csv(f,dtype={"unit":str},usecols=["unit","week_end",COL]); r["ds"]=(pd.to_datetime(r.week_end).dt.date-timedelta(days=6)).astype(str)
    rc, rs = chg(r.pivot(index="ds",columns="unit",values=COL))
    yo13=(lsh(C,range(o-12,o+1))-lsh(C,range(o-12-LAG,o+1-LAG)))[keep][km]
    yo4=(lsh(C,range(o-3,o+1))-lsh(C,range(o-3-LAG,o+1-LAG)))[keep][km]
    Y=W[S].sum(0); ts=np.mean([t[1] for t in T],0)
    sp=P.spearman
    rows.append(dict(origin=str(weeks[o]),
        seoul_bias_tft=ts.sum()/Y.sum()-1, seoul_bias_ridge=rs.sum()/Y.sum()-1,
        lvl_err_tft=np.median(np.abs(ts/Y-1)), lvl_err_ridge=np.median(np.abs(rs/Y-1)),
        sd_pred_tft=tm.std(), sd_pred_ridge=rc.std(), sd_truth=gt.std(),
        rho_tft_truth=sp(tm,gt), rho_ridge_truth=sp(rc,gt), rho_tft_ridge=sp(tm,rc),
        rho_tft_yo4=sp(tm,yo4), rho_ridge_yo4=sp(rc,yo4), rho_yo4_truth=sp(yo4,gt), rho_yo13_truth=sp(yo13,gt),
        seed_agree=np.mean([sp(T[i][0],T[j][0]) for i in range(3) for j in range(i+1,3)]),
        p10_seeds=np.mean([len(P.topk(t[0])&P.topk(gt))/len(P.topk(gt)) for t in T]),
        p10_seedmean=len(P.topk(tm)&P.topk(gt))/len(P.topk(gt)),
        p10_yo4=len(P.topk(yo4)&P.topk(gt))/len(P.topk(gt))))
d=pd.DataFrame(rows); print(len(d)); print(d.drop(columns="origin").mean().round(3).to_string())
