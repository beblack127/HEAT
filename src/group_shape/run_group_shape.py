"""Group-shape experiment (config/group_shape_plan.yaml): baseline_v2 with the last-year shape partly borrowed from
similar dongs. Level, 13 weeks, the 40 level origins, S4 input, raw truth, masked weeks not scored, data to 2025-08.
Usage: python src/group_shape/run_group_shape.py <codex_root> <out_dir>
"""
import json, os, sys
from datetime import date
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gt_refine"))
import panel as P

ROOT, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
LAG, H, LAM = P.LAG, 13, 4
KGRID = [0.0, 0.25, 0.5, 0.75, 1.0]
weeks, dongs, W, C = P.load_weekly_extended(ROOT)
n, N = W.shape
widx = {w: i for i, w in enumerate(weeks)}
mask = P.anomaly_mask(weeks)
REF = lambda t: widx[P.holiday_ref_week(weeks[t])]
m23 = W[[i for i, w in enumerate(weeks) if w.year == 2023]].mean(0)
A = pd.read_csv(os.path.join(P.HEAT, "data", "processed", "group_shape", "dong_attributes.csv"), dtype={"dong_code8": str}).set_index("dong_code8").reindex(dongs)
assert not A.group_attr.isna().any()
hol = np.array([w in P._TOUCH for w in weeks])
sem = np.array([w.month in (3, 9) and w.day <= 14 for w in weeks])

# per origin: recent mean, last-year rows for all 13 weeks, scored rows
O = {}
for o in range(LAG + 12, n - H):
    T = [t for t in range(o + 1, o + H + 1) if not mask[t]]
    if T:
        LYall = C[[REF(t) for t in range(o + 1, o + H + 1)]]
        O[o] = dict(M=C[o - 12:o + 1].mean(0), LYall=LYall, LYmean=LYall.mean(0), rows=[t - o - 1 for t in T], T=T, Y=W[T])
ev = [o for o in O if sum(p + H <= o for p in O) >= 10]


def group_shape(LYall, LYmean, g):
    a = np.empty_like(LYall)
    tot_all, totm_all = LYall.sum(1), LYmean.sum()
    for k in np.unique(g):
        j = g == k
        s, sm = LYall[:, j].sum(1, keepdims=True), LYmean[j].sum()
        if j.sum() == 1:
            a[:, j] = ((tot_all[:, None] - LYall[:, j]) / (totm_all - LYmean[j]))
        else:
            a[:, j] = (s - LYall[:, j]) / (sm - LYmean[j])
    return a


def ly_k(d, ag, k):
    own = d["LYall"] / d["LYmean"]
    return (d["LYmean"] * ((1 - k) * own + k * ag))[d["rows"]]


def fit_w(tr, LYs):
    D = np.vstack([(LYs[p] - O[p]["M"]) / m23 for p in tr]); E = np.vstack([(O[p]["Y"] - O[p]["M"]) / m23 for p in tr])
    num, S = (D * E).sum(0), (D ** 2).sum(0); cg = num.sum() / S.sum()
    return cg + S / (S + LAM * np.median(S)) * (num / S - cg)


def run(g):
    AG = {o: group_shape(O[o]["LYall"], O[o]["LYmean"], g) for o in O} if g is not None else None
    LYk = {k: {o: ly_k(O[o], AG[o] if AG else 0, k) for o in O} for k in (KGRID if g is not None else [0.0])}
    res = []
    for o in ev:
        tr = [p for p in O if p + H <= o]
        best = None
        for k in LYk:
            w = fit_w(tr, LYk[k])
            ins = sum(np.abs(O[p]["Y"] - (O[p]["M"] + w * (LYk[k][p] - O[p]["M"]))).sum() for p in tr) / sum(O[p]["Y"].sum() for p in tr)
            if best is None or ins < best[0] - 1e-12:
                best = (ins, k, w)
        _, k, w = best
        d = O[o]; F = d["M"] + w * (LYk[k][o] - d["M"]); Y = d["Y"]
        T = np.array(d["T"]); hm, sm = hol[T], sem[T]
        sf, sy = F.std(0) / F.mean(0), Y.std(0) / Y.mean(0)
        res.append({"origin": str(weeks[o]), "k": k, "wape": np.abs(Y - F).sum() / Y.sum(),
                    "hol_abs": np.abs(Y - F)[hm].sum(), "hol_y": Y[hm].sum(), "sem_abs": np.abs(Y - F)[sm].sum(), "sem_y": Y[sm].sum(),
                    "shape_ratio": float(np.median(sf / np.maximum(sy, 1e-9))) if len(T) > 2 else np.nan})
    return pd.DataFrame(res)


def mbb(d, L=13, B=10000):
    rng = np.random.default_rng(0); n_ = len(d); kk = int(np.ceil(n_ / L))
    idx = (rng.integers(0, n_, size=(B, kk))[:, :, None] + np.arange(L)) % n_
    return float((d[idx.reshape(B, -1)[:, :n_]].mean(1) > 0).mean())


def blocks(origins, d):
    d0 = date.fromisoformat(origins[0]); blk = np.array([(date.fromisoformat(o) - d0).days // 7 // H for o in origins])
    bm = np.array([d[blk == b].mean() for b in sorted(set(blk))])
    return [int((bm > 1e-9).sum()), int((abs(bm) <= 1e-9).sum()), int((bm < -1e-9).sum())]


base = run(None)
summ = lambda r: {"wape": round(r.wape.mean() * 100, 3), "holiday_wape": round(r.hol_abs.sum() / r.hol_y.sum() * 100, 3),
                  "semester_start_wape": round(r.sem_abs.sum() / r.sem_y.sum() * 100, 3), "shape_ratio_median": round(float(r.shape_ratio.median()), 3)}
out = {"origins": len(ev), "dongs": N, "baseline_v2": summ(base)}
base.to_csv(os.path.join(OUT, "baseline_v2_by_origin.csv"), index=False, float_format="%.5f")
plac = []
for s in range(20):
    g = np.random.default_rng(s).permutation(A.group_attr.to_numpy())
    plac.append(run(g).wape.mean() * 100)
out["placebo_attr_relabel"] = {"wape_mean": round(float(np.mean(plac)), 3), "wape_min": round(float(np.min(plac)), 3), "wape_max": round(float(np.max(plac)), 3)}
for name in ("attr", "behavior"):
    r = run(A[f"group_{name}"].to_numpy())
    r.to_csv(os.path.join(OUT, f"{name}_by_origin.csv"), index=False, float_format="%.5f")
    d = (base.wape - r.wape).to_numpy()
    s = summ(r); bs = mbb(d)
    s.update({"origin_better_equal_worse": [int((d > 1e-12).sum()), int((abs(d) <= 1e-12).sum()), int((d < -1e-12).sum())],
              "bootstrap_share_better": round(bs, 3), "blocks_13w": blocks(list(r.origin), d),
              "placebo_beaten": int(sum(s["wape"] < p for p in plac)), "k_chosen": r.k.value_counts().sort_index().to_dict()})
    s["rule"] = {"1_mean_lower": s["wape"] < out["baseline_v2"]["wape"], "2_bootstrap_ge_0.90": bs >= 0.9,
                 "3_blocks_won_ge_lost": s["blocks_13w"][0] >= s["blocks_13w"][2], "4_placebo_19_of_20": s["placebo_beaten"] >= 19}
    out[name] = s
json.dump(out, open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
print(json.dumps(out, ensure_ascii=False, indent=1, default=float))
