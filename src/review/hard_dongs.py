"""Which dongs does baseline_v2 miss badly, and what do they share? (2026-12-05)
Same setting as error_concentration.py: 40 level origins, 424 dongs, 13 weeks, S4 input, raw truth, masked weeks dropped.
Per dong: WAPE, signed bias, how much error comes from the 13-week level vs week-to-week, share from spike weeks.
Traits are computed from 2023 only (before every scored week) so they could flag hard dongs in advance.
Usage: python src/review/hard_dongs.py <codex_root>
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src/gt_refine"); import panel as P
weeks, dongs, W, C = P.load_weekly_extended(sys.argv[1]); n=len(weeks); LAG,H,LAM=52,13,4
widx={w:i for i,w in enumerate(weeks)}; mask=P.anomaly_mask(weeks); REF=lambda t: widx[P.holiday_ref_week(weeks[t])]
i23=[i for i,w in enumerate(weeks) if w.year==2023 and not mask[i]]; i24=[i for i,w in enumerate(weeks) if w.year==2024 and not mask[i]]
m23=W[i23].mean(0)
L={}
for o in range(LAG+12, n-H):
    T=[t for t in range(o+1,o+H+1) if not mask[t]]
    if T: L[o]=(C[o-12:o+1].mean(0), C[[REF(t) for t in T]], W[T], T)
ev=[o for o in L if sum(p+H<=o for p in L)>=10]
med=np.array([[np.median(np.r_[W[max(0,t-4):t,j],W[t+1:t+5,j]]) for j in range(W.shape[1])] for t in range(n)])
spike=(W>1.25*med)|(W<0.8*med)
J=len(dongs); AE=np.zeros(J); Y=np.zeros(J); SE=np.zeros(J); LVL=np.zeros(J); AESP=np.zeros(J); YO=[]
for o in ev:
    tr=[p for p in L if p+H<=o]
    D=np.vstack([(L[p][1]-L[p][0])/m23 for p in tr]); E=np.vstack([(L[p][2]-L[p][0])/m23 for p in tr])
    num,S=(D*E).sum(0),(D**2).sum(0); cg=num.sum()/S.sum(); w=cg+S/(S+LAM*np.median(S))*(num/S-cg)
    M,LY,Yt,T=L[o]; F=M+w*(LY-M); e=F-Yt; ae=np.abs(e)
    AE+=ae.sum(0); Y+=Yt.sum(0); SE+=e.sum(0); LVL+=np.abs(e.sum(0)); AESP+=(ae*spike[T]).sum(0)
    YO.append(ae.sum(0)/Yt.sum(0))
YO=np.array(YO)  # origin x dong WAPE
t=pd.DataFrame({"dong":dongs,"wape":AE/Y,"bias":SE/Y,"level_share":LVL/AE,"spike_err_share":AESP/AE})
# traits from 2023 (and 2023->2024 for repeatability, also before most scored weeks; flagged as such)
lw=np.log(np.maximum(W,1))
t["size23"]=m23
t["wk_noise23"]=np.median(np.abs(np.diff(lw[i23],axis=0)),0)      # typical week-to-week log change
t["spike_rate23"]=spike[i23].mean(0)
sh23=lw[i23]-lw[i23].mean(0)
# yearly repeatability: corr of 2023 and 2024 weekly shape on matching weeks (364 days apart)
pairs=[(widx[weeks[i]],widx.get(weeks[i]+pd.Timedelta(days=364))) for i in i23]; pairs=[(a,b) for a,b in pairs if b is not None and not mask[b]]
A=lw[[a for a,_ in pairs]]; B=lw[[b for _,b in pairs]]; A=A-A.mean(0); B=B-B.mean(0)
t["yoy_repeat"]=(A*B).sum(0)/np.sqrt((A**2).sum(0)*(B**2).sum(0))
t["growth_23_24"]=np.abs(np.log(W[i24].mean(0)/m23))
st=pd.read_csv("data/processed/steps/steps.csv"); st=st[st.kind!="seasonal"] if "kind" in st else st
t["n_steps"]=t.dong.map(st.dong.astype(str).value_counts()).fillna(0).astype(int)
tf=pd.read_csv("data/processed/transfers/transfers.csv"); tfd=set(tf.dong_up.astype(str))|set(tf.dong_down.astype(str))
t["transfer"]=t.dong.isin(tfd)
t["below_floor"]=~P.size_floor(weeks,W)
at=pd.read_csv("data/processed/group_shape/dong_attributes.csv",dtype={"dong_code8":str}); t=t.merge(at,left_on="dong",right_on="dong_code8",how="left")
t["event_venue"]=t.name.fillna("").str.contains("잠실2동|오륜동|성산2동|고척1동")
t["stable_wape_origins"]=(YO>np.median(YO)).mean(0)
t=t.sort_values("wape",ascending=False).reset_index(drop=True)
k=int(round(0.1*J)); t["hard"]=t.index<k
t.to_csv("reports/review/hard_dongs.csv",index=False,float_format="%.4f")
num=["wape","bias","level_share","spike_err_share","size23","wk_noise23","spike_rate23","yoy_repeat","growth_23_24","n_steps",
     "fnb_per_km2","stations_500m","sk_golmok_share","sk_baldal_share","sk_market_share","sk_tourist_share","water_share","border_km","river_km","center_km"]
print(f"worst {k} dongs vs rest (median), and Spearman with dong WAPE over all {J}")
for c in num:
    print(f"{c:18s} hard {t.loc[t.hard,c].median():9.3f}  rest {t.loc[~t.hard,c].median():9.3f}  rho {t[c].rank().corr(t.wape.rank()):+.2f}")
for c in ["transfer","event_venue","below_floor"]: print(c,"hard",int(t.loc[t.hard,c].sum()),"of",k,"| rest",int(t.loc[~t.hard,c].sum()),"of",J-k)
print("bias sign among hard: over",int((t.loc[t.hard,"bias"]>0).sum()),"under",int((t.loc[t.hard,"bias"]<0).sum()))
print("group_behavior counts hard:",t.loc[t.hard,"group_behavior"].value_counts().sort_index().to_dict(),"all:",t.group_behavior.value_counts().sort_index().to_dict())
# can 2023 traits flag hard dongs in advance? rank by a simple 2023-only score
s=t.wk_noise23.rank()+t.spike_rate23.rank()-t.yoy_repeat.rank()-np.log(t.size23).rank()
hit=t.loc[s.sort_values(ascending=False).index[:k],"hard"].mean(); print(f"2023-only score (noise+spikes-repeat-size): top {k} contains {hit:.2f} of true hard dongs; rho with WAPE {s.rank().corr(t.wape.rank()):+.2f}")
for c in ["wk_noise23","spike_rate23","yoy_repeat","size23"]:
    hc=t.loc[(t[c].rank(ascending=(c in('yoy_repeat','size23')))<=k).values,"hard"].mean(); print(f"  {c} alone: top {k} contains {hc:.2f}")
print("\nworst 15:"); print(t.head(15)[["name","wape","bias","level_share","spike_err_share","size23","yoy_repeat","n_steps","transfer"]].to_string(float_format=lambda v:f"{v:.3f}"))
