"""Where the level error of baseline_v2 concentrates (2026-12-05): 40 level origins, 424 dongs, 13 weeks, S4 input, raw
truth, masked weeks not scored. Share of total absolute error from the worst dong-weeks and dongs, from spike/dip weeks
(raw value off by > +25% / < -20% from the median of the 4 weeks on each side), 13-week mean error, and whether a dong's
error persists (first vs second half of origins). Usage: python src/review/error_concentration.py <codex_root>
"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, "src/gt_refine"); import panel as P
weeks, dongs, W, C = P.load_weekly_extended(sys.argv[1]); n=len(weeks); LAG,H,LAM=52,13,4
widx={w:i for i,w in enumerate(weeks)}; mask=P.anomaly_mask(weeks); REF=lambda t: widx[P.holiday_ref_week(weeks[t])]
m23=W[[i for i,w in enumerate(weeks) if w.year==2023]].mean(0)
L={}
for o in range(LAG+12, n-H):
    T=[t for t in range(o+1,o+H+1) if not mask[t]]
    if T: L[o]=(C[o-12:o+1].mean(0), C[[REF(t) for t in T]], W[T], T)
ev=[o for o in L if sum(p+H<=o for p in L)>=10]
AE=[]; rec=[]
for o in ev:
    tr=[p for p in L if p+H<=o]
    D=np.vstack([(L[p][1]-L[p][0])/m23 for p in tr]); E=np.vstack([(L[p][2]-L[p][0])/m23 for p in tr])
    num,S=(D*E).sum(0),(D**2).sum(0); cg=num.sum()/S.sum(); w=cg+S/(S+LAM*np.median(S))*(num/S-cg)
    M,LY,Y,T=L[o]; F=M+w*(LY-M); ae=np.abs(Y-F)
    for k,t in enumerate(T):
        for j in range(len(dongs)):
            rec.append((o,t,j,ae[k,j],Y[k,j],F[k,j]))
    # 13-week mean error per dong
d=pd.DataFrame(rec,columns=["o","t","j","ae","y","f"])
tot=d.ae.sum(); print("WAPE", round(tot/d.y.sum()*100,2), "dong-weeks", len(d))
# concentration by dong-week
s=np.sort(d.ae.values)[::-1]; c=np.cumsum(s)/tot
for q in (0.01,0.05,0.10): print(f"top {q:.0%} dong-weeks share of abs error", round(c[int(q*len(s))-1],3))
# by dong
byj=d.groupby("j").agg(ae=("ae","sum"),y=("y","sum")); byj["wape"]=byj.ae/byj.y
sj=byj.ae.sort_values(ascending=False); cj=np.cumsum(sj.values)/tot
for k in (10,21,42): print(f"top {k} dongs share of abs error", round(cj[k-1],3))
# relative to weekly spikes: weeks where y > 1.25 * median of neighbors (+-4 weeks) in raw data
med=np.array([[np.median(np.r_[W[max(0,t-4):t,j],W[t+1:t+5,j]]) for j in range(W.shape[1])] for t in range(n)])
spike=(W>1.25*med)|(W<0.8*med)
d["spike"]=spike[d.t.values,d.j.values]
print("spike/dip dong-weeks share", round(d.spike.mean(),3), "their share of abs error", round(d.ae[d.spike].sum()/tot,3))
print("WAPE without spike/dip weeks", round(d.ae[~d.spike].sum()/d.y[~d.spike].sum()*100,2))
# 13-week mean error per dong-origin and how much a dong's error persists (first half vs second half of origins)
g=d.groupby(["o","j"]).agg(y=("y","mean"),f=("f","mean"),ae=("ae","sum"),ys=("y","sum")); g["e13"]=abs(g.y-g.f)/g.y; g["wk"]=g.ae/g.ys
print("13-week mean error: median", round(g.e13.median(),3), "share within 10%", round((g.e13<=0.1).mean(),3))
print("weekly WAPE per dong-origin median", round(g.wk.median(),3))
os_=sorted(d.o.unique()); h1=set(os_[:len(os_)//2])
a=d[d.o.isin(h1)].groupby("j").apply(lambda x: x.ae.sum()/x.y.sum()); b=d[~d.o.isin(h1)].groupby("j").apply(lambda x: x.ae.sum()/x.y.sum())
print("dong WAPE first half vs second half rank corr", round(pd.Series(a).rank().corr(pd.Series(b).rank()),3))
q=pd.qcut(a.rank(method="first"),5,labels=False)
print("second-half WAPE by first-half quintile (best..worst)", [round(float(d[(~d.o.isin(h1))&(d.j.isin(q[q==k].index))].ae.sum()/d[(~d.o.isin(h1))&(d.j.isin(q[q==k].index))].y.sum()*100),2) for k in range(5)])
