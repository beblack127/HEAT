"""TFT vs 준혁 ridge v2_final on emerging, per input correction and per horizon (config/jaemin_plan.yaml, condition 5
and the 4 / 8-week sub-horizons promised with the run).

Both models are scored here with the same masked truth (raw data, weeks dropped in pairs, size floor minus count-transfer
dongs). Ridge forecasts: junhyeok-common heat_ml/common/runs/<correction>/ridge_<origin+6d>.csv.gz, column
blend_aligned_level (the v2_final champion). TFT: <tft_root>/<correction>/tft_seed*.csv, mean of the seeds' medians.
Corrections: s4 -> s4, none -> none, legacy (/1.52) -> legacy, perdong (재민 per-dong S4) -> daily_jan_did (준혁 per-dong;
not the same method, as in 준혁's 11-30 table). Sub-horizons h = 4, 8 use the first h weeks of the same 13-week
forecasts, on the origins where both models exist.
Usage: python src/attn/score_attn_all.py <codex_root> <tft_root> <ridge_runs_root> <out_dir>
"""
import glob, json, math, os, sys
from datetime import date, timedelta
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gt_refine"))
import panel as P

ROOT, TFT, RID, OUT = sys.argv[1:5]
os.makedirs(OUT, exist_ok=True)
COL = "ridge|base_lag0_aligned+holiday+festival_sens+semester+semester_amp|blend_aligned_level"
LAG = P.LAG
weeks, dongs, W, C = P.load_weekly_extended(ROOT)
n = len(weeks); widx = {w: i for i, w in enumerate(weeks)}
keep = P.size_floor(weeks, W); KD = np.array(dongs)[keep]
mask = P.anomaly_mask(weeks)
ok = np.array([not mask[t] and (t < LAG or not mask[t - LAG]) for t in range(n)])
TR = P.load_transfers()
lsh = lambda X, rows: np.log(X[rows].sum(0) / X[rows].sum())
CORR = {"s4": "s4", "none": "none", "legacy": "legacy", "perdong": "daily_jan_did"}


def tft_mats(corr):
    fs = sorted(glob.glob(os.path.join(TFT, corr, "tft_seed*.csv")))
    if not fs:
        return None, 0
    d = pd.concat([pd.read_csv(f, dtype={"unique_id": str}) for f in fs])
    g = d.groupby(["origin", "unique_id", "ds"]).q50.mean().reset_index()
    out = {}
    for o, s in g.groupby("origin"):
        out[o] = s.pivot(index="ds", columns="unique_id", values="q50")
    return out, len(fs)


def ridge_mat(corr, o):
    f = os.path.join(RID, CORR[corr], f"ridge_{weeks[o] + timedelta(days=6)}.csv.gz")
    if not os.path.exists(f):
        return None
    d = pd.read_csv(f, dtype={"unit": str}, usecols=["unit", "week_end", COL])
    d["ds"] = (pd.to_datetime(d.week_end).dt.date - timedelta(days=6)).astype(str)
    return d.pivot(index="ds", columns="unit", values=COL)


def p10(pred, o, S, km):
    m = pred.reindex(index=[str(weeks[t]) for t in S], columns=dongs).to_numpy(float)
    s = m.sum(0)
    p = (np.log(s / s.sum()) - lsh(W, [t - LAG for t in S]))[keep][km]
    return p


def mbb(d, L=13, B=10000):
    rng = np.random.default_rng(0); n_ = len(d); k = int(np.ceil(n_ / L))
    idx = (rng.integers(0, n_, size=(B, k))[:, :, None] + np.arange(L)) % n_
    return float((d[idx.reshape(B, -1)[:, :n_]].mean(1) > 0).mean())


def blocks(origins, d, h=13):
    d0 = date.fromisoformat(origins[0]); blk = np.array([(date.fromisoformat(o) - d0).days // 7 // h for o in origins])
    bm = np.array([d[blk == b].mean() for b in sorted(set(blk))])
    return [int((bm > 1e-9).sum()), int((abs(bm) <= 1e-9).sum()), int((bm < -1e-9).sum())]


res, rows = {}, []
for corr in CORR:
    T, ns = tft_mats(corr)
    if T is None:
        continue
    for h in ((13, 8, 4) if corr == "s4" else (13,)):
        for o in range(12 + LAG, n - h):
            if str(weeks[o]) not in T:
                continue
            R = ridge_mat(corr, o)
            if R is None:
                continue
            S = [t for t in range(o + 1, o + h + 1) if ok[t]]
            if len(S) < math.ceil(h / 2):
                continue
            km = ~np.isin(KD, list(P.transfer_affected(weeks, o, h, TR)))
            gt = (lsh(W, S) - lsh(W, [t - LAG for t in S]))[keep][km]
            tt = P.topk(gt)
            a, b = p10(T[str(weeks[o])], o, S, km), p10(R, o, S, km)
            rows.append({"correction": corr, "h": h, "origin": str(weeks[o]), "tft_P@10": round(len(P.topk(a) & tt) / len(tt), 4),
                         "ridge_P@10": round(len(P.topk(b) & tt) / len(tt), 4), "tft_spearman": P.spearman(a, gt), "ridge_spearman": P.spearman(b, gt)})
df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "tft_vs_ridge_by_origin.csv"), index=False, float_format="%.4f")
for (corr, h), d in df.groupby(["correction", "h"]):
    x = (d["tft_P@10"] - d["ridge_P@10"]).to_numpy()
    res[f"{corr}_h{h}"] = {"origins": len(d), "tft_P@10": round(d["tft_P@10"].mean(), 4), "ridge_P@10": round(d["ridge_P@10"].mean(), 4),
                           "tft_spearman": round(d.tft_spearman.mean(), 4), "ridge_spearman": round(d.ridge_spearman.mean(), 4),
                           "origin_better_equal_worse": [int((x > 1e-9).sum()), int((abs(x) <= 1e-9).sum()), int((x < -1e-9).sum())],
                           "bootstrap_share_above_0": round(mbb(x), 3) if len(x) >= 13 else None, "blocks": blocks(list(d.origin), x, h)}
c5 = [k for k in ("s4_h13", "none_h13", "legacy_h13", "perdong_h13") if k in res]
res["condition5_corrections_with_bootstrap_ge_0.80"] = f"{sum((res[k]['bootstrap_share_above_0'] or 0) >= 0.8 for k in c5)} of {len(c5)}"
json.dump(res, open(os.path.join(OUT, "tft_vs_ridge_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1))
