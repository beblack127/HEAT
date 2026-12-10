"""Post-hoc check after hard_dongs.py (2026-12-05, result already seen, not a selection run).
Hard dongs' error is almost all 13-week level error (same sign within an origin). baseline_v2 F = M + w(LY - M) pulls toward
last year's raw level, which is wrong after a step. Compare, same origins/weeks/mask:
  v2   : M + w(LY - M)                         (baseline_v2)
  anch : M + w(LY - LYM),  LYM = mean of C over the 13 weeks ending 52 weeks before origin (last year's shape only)
  mult : M * (LY / LYM)^w
  M    : recent 13-week mean only
  gate_x: mult where the dong's year-over-year level change |log(M/LYM)| differs from the Seoul median by more than x, else v2
          (x in 0.15/0.20/0.30 tried after seeing the results above; known at the origin, no future data)
Reports WAPE overall, on the worst 42 dongs (by v2), and by hard-dong class.
Usage: python src/review/hard_dongs_level.py <codex_root>
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src/gt_refine"); import panel as P
weeks, dongs, W, C = P.load_weekly_extended(sys.argv[1]); n=len(weeks); LAG,H,LAM=52,13,4
widx={w:i for i,w in enumerate(weeks)}; mask=P.anomaly_mask(weeks); REF=lambda t: widx[P.holiday_ref_week(weeks[t])]
m23=W[[i for i,w in enumerate(weeks) if w.year==2023]].mean(0)
L={}
for o in range(LAG+12, n-H):
    T=[t for t in range(o+1,o+H+1) if not mask[t]]
    if T: L[o]=(C[o-12:o+1].mean(0), C[[REF(t) for t in T]], W[T], T, C[o-12-52:o+1-52].mean(0))
ev=[o for o in L if sum(p+H<=o for p in L)>=10]
def wfit(tr, base):
    D=np.vstack([(L[p][1]-base(p))/m23 for p in tr]); E=np.vstack([(L[p][2]-L[p][0])/m23 for p in tr])
    num,S=(D*E).sum(0),(D**2).sum(0); cg=num.sum()/S.sum(); return cg+S/(S+LAM*np.median(S))*(num/S-cg)
J=len(dongs); AE={k:np.zeros(J) for k in ["v2","anch","mult","M","gate_0.15","gate_0.20","gate_0.30"]}; Y=np.zeros(J); WIN={k:[] for k in AE}
for o in ev:
    tr=[p for p in L if p+H<=o]; M,LY,Yt,T,LYM=L[o]
    w1=wfit(tr, lambda p: L[p][0]); w2=wfit(tr, lambda p: L[p][4])
    F={"v2":M+w1*(LY-M), "anch":M+w2*(LY-LYM), "mult":M*(LY/np.maximum(LYM,1))**np.clip(w2,0,1.5), "M":np.broadcast_to(M,Yt.shape)}
    g=np.abs(np.log(M/np.maximum(LYM,1))-np.median(np.log(M/np.maximum(LYM,1))))
    for x in (0.15,0.20,0.30): F[f"gate_{x:.2f}"]=np.where(g>x,F["mult"],F["v2"])
    for k in F: a=np.abs(Yt-F[k]).sum(0); AE[k]+=a; WIN[k].append(a.sum()/Yt.sum())
    Y+=Yt.sum(0)
t=pd.read_csv("reports/review/hard_dongs.csv",dtype={"dong":str}).set_index("dong").loc[dongs]
hard=t.hard.values
cls=np.where(t.event_venue,"event venue",np.where(t.transfer,"transfer",np.where(t.n_steps>0,"step (steps.csv)","other")))
print("WAPE %   all424   hard42   rest   | origins better than v2 (all dongs)")
for k in AE:
    o_b=sum(a<b for a,b in zip(WIN[k],WIN["v2"]))
    print(f"{k:5s} {AE[k].sum()/Y.sum()*100:7.2f} {AE[k][hard].sum()/Y[hard].sum()*100:8.2f} {AE[k][~hard].sum()/Y[~hard].sum()*100:7.2f}   | {o_b}/{len(ev)}")
print("\nhard dongs by class (count, WAPE % v2 / anch / mult / M)")
for c in ["event venue","transfer","step (steps.csv)","other"]:
    s=hard&(cls==c); print(f"{c:18s} {s.sum():3d}  "+" / ".join(f"{AE[k][s].sum()/Y[s].sum()*100:5.1f}" for k in AE))
print("\nshare of all v2 abs error from hard dongs:", round(AE["v2"][hard].sum()/AE["v2"].sum(),3))
