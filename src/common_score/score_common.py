"""Common scoring with the metrics agreed on Slack (config/common_scoring.yaml). Built on 준혁 heat_ml/common/score_lag.py.

Usage:
  python src/common_score/score_common.py --jc <junhyeok-common checkout> --mlp <dir with heat_dl/runs/s4_lag_*> \
      --peaks <B_peaks_explained.csv> --source <diagnose_source_change.json> --out reports/common_score [--a_ens <dir>]
"""
import argparse, json, sys
from datetime import timedelta
from pathlib import Path
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
for k in ("jc", "mlp", "peaks", "source", "out"):
    ap.add_argument(f"--{k}", required=True)
ap.add_argument("--a_ens", default=None)
A = ap.parse_args()
JC, OUT = Path(A.jc), Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(JC))
import heat_ml.common.score_lag as SL
from heat_dl.s4 import LAG, Masked, S4Panel, spearman, topk
from heat_ml.common.score_rule import COND, blocks, load_runs, mat, mbb
from heat_ml.common.release_lag import last_known_week
from src.gt_refine.panel import holiday_ref_week

H, LAM, XG = 13, 4, 0.40
MODES = ("fill_lastyear", "none")
s4 = S4Panel(); M = Masked(s4); units = list(s4.units); jcols = [units.index(d) for d in M.dongs]
LH = SL.LagHistory(M); dongs = np.array(M.dongs); weeks = M.weeks; n = len(weeks)
widx = {w: i for i, w in enumerate(weeks)}
ref = lambda t: widx[pd.Timestamp(holiday_ref_week((weeks[t] - timedelta(days=6)).date())) + timedelta(days=6)]
m23 = M.W[[i for i, w in enumerate(weeks) if w.year == 2023]].mean(0)

# ---- dong exclusions -------------------------------------------------------------------------------------------
SRC39 = set(json.load(open(A.source, encoding="utf-8"))["2025-09_step_dongs_over_20pct"])
assert len(SRC39) == 39, len(SRC39)
st = pd.read_csv(JC / "data/processed/steps/steps.csv", dtype={"dong": str}) if (JC / "data/processed/steps/steps.csv").exists() \
    else pd.read_csv(Path(__file__).resolve().parents[2] / "data/processed/steps/steps.csv", dtype={"dong": str})
STEPS = [(pd.Timestamp(w) + timedelta(days=6), d) for w, d, k in zip(st.week, st.dong, st.kind) if k in ("single", "pair")]
pk = pd.read_csv(A.peaks, dtype={"unit": str})
pk = pk[pk.explained_by.isin(["설명 안 됨", "2025-09 자료 변경 전후(행사 아님)"])]
SPIKE = {}
for d, u in zip(pd.to_datetime(pk.date), pk.unit):
    SPIKE.setdefault(d + timedelta(days=(6 - d.weekday()) % 7), set()).add(u)


def window(o):
    return weeks[max(0, o - LAG - 12)], weeks[min(n - 1, o + H)]


def excl(o, rows):
    """sets of dongs to drop at origin o: base (transfer + source-step if the window reaches 2025-09), steps, spikes."""
    lo, hi = window(o)
    base = set(M.transfer_affected(o, H)) | (SRC39 if hi >= pd.Timestamp("2025-09-01") else set())
    stp = {d for w, d in STEPS if lo <= w <= hi}
    spk = set().union(*[SPIKE.get(weeks[t], set()) | SPIKE.get(weeks[t - LAG], set()) for t in rows]) if rows else set()
    return base, stp, spk


# ---- forecasts -------------------------------------------------------------------------------------------------
def mlp_runs(mode):
    out = {}
    for f in sorted((Path(A.mlp) / f"heat_dl/runs/s4_lag_{mode}").glob("c_mlp_*.csv.gz")):
        d = pd.read_csv(f, dtype={"unit": str}, parse_dates=["origin", "week_end"])
        d["p"] = d[[c for c in d.columns if c.startswith("seed")]].mean(axis=1)
        out[d.origin.iloc[0]] = d.pivot(index="h", columns="unit", values="p").reindex(columns=units).to_numpy(float)[:, jcols]
    return out


def a_ens_runs(mode):
    if not A.a_ens:
        return {}
    p = Path(A.a_ens) / ("s4" if mode == "none" else f"s4_lag_{mode}")
    return {o: mat(d, d.columns[-1], units)[:, jcols] for o, d in load_runs(p).items()} if p.exists() else {}


def level_models(mode):
    """baseline_v2 and gate forecasts (13 x 424, NaN on masked weeks) and per-origin flagged dongs, as score_lag."""
    L = {}
    for o in range(LAG + 12, n - H):
        T = [t for t in range(o + 1, o + H + 1) if not M.mask[t]]
        if not T:
            continue
        X, e = LH.at(o, mode)
        L[o] = dict(M=np.nanmean(X[e - 12:e + 1], axis=0), LY=M.C[[ref(t) for t in T]], Y=M.W[T], T=T,
                    LYM=M.C[o - 12 - LAG:o + 1 - LAG].mean(0))
    ev = [o for o in L if sum(p + H <= o for p in L) >= 10]
    out = {}
    for o in ev:
        a = int(weeks.get_loc(last_known_week(weeks[o]))) if mode != "none" else o
        tr = [p for p in L if p + H <= a]
        def fitw(key):
            D = np.vstack([(L[p]["LY"] - L[p][key]) / m23 for p in tr]); E = np.vstack([(L[p]["Y"] - L[p]["M"]) / m23 for p in tr])
            num, S = (D * E).sum(0), (D ** 2).sum(0); cg = num.sum() / S.sum()
            return cg + S / (S + LAM * np.median(S)) * (num / S - cg)
        w, w2 = fitw("M"), fitw("LYM")
        ae = sum(np.abs(L[p]["Y"] - (L[p]["M"] + w * (L[p]["LY"] - L[p]["M"]))).sum(0) for p in tr)
        ys = sum(L[p]["Y"].sum(0) for p in tr)
        d = L[o]; lr = np.log(d["M"] / d["LYM"]); g = np.abs(lr - np.median(lr)) > XG
        B = np.full((H, len(dongs)), np.nan); G = B.copy()
        for k, t in enumerate(d["T"]):
            b = d["M"] + w * (d["LY"][k] - d["M"])
            s = d["M"] * (d["LY"][k] / d["LYM"]) ** np.clip(w2, 0, 1.5)
            B[t - o - 1] = b; G[t - o - 1] = np.where(g, s, b)
        out[o] = dict(baseline_v2=B, gate=G, past_wape=ae / ys, train=len(tr), switched=float(g.mean()))
    return out


# 준혁 v2_ly (junhyeok-common 4a8b8e7 / 26320ec, heat_ml/common/score_v2_shift.make), added 2026-12-06 at his request
try:
    from heat_ml.common.score_v2_shift import make as _v2make
    V2SHIFT = _v2make(s4, M, LH)[0]
except ImportError:
    V2SHIFT = None

# ---- scoring ---------------------------------------------------------------------------------------------------
em_rows, lv_rows = [], []
for mode in MODES:
    R = load_runs(JC / ("heat_ml/common/runs/s4" if mode == "none" else f"heat_ml/common/runs/s4_lag_{mode}"))
    R = {o: mat(d, f"{COND}|blend_aligned_level", units)[:, jcols] for o, d in R.items()}
    ML, AE = mlp_runs(mode), a_ens_runs(mode)
    def cands(origin):
        c = {}
        if origin in R:
            c["ridge v2_final"] = R[origin]
            if origin in ML:
                c["DL v2"] = 0.5 * (R[origin] + ML[origin])
        if origin in AE:
            c["a_ens"] = AE[origin]
        return c
    # emerging
    for o in M.origins(H):
        origin = weeks[o]; g, _ = M.truth(o, H); X, e = LH.at(o, mode); S = M.scored_weeks(o, H)
        preds = {"blend": SL.blend_at(M, X, e, o)}
        preds.update({k: M.predicted_change(o, H, v) for k, v in cands(origin).items()})
        base, stp, spk = excl(o, S)
        sets = {"clean": ~np.isin(M.kdongs, list(base)), "clean_no_steps": ~np.isin(M.kdongs, list(base | stp)),
                "clean_no_spikes": ~np.isin(M.kdongs, list(base | spk)), "old": ~np.isin(M.kdongs, list(M.transfer_affected(o, H)))}
        for name, p in preds.items():
            r = {"mode": mode, "origin": origin, "candidate": name}
            for sn, km in sets.items():
                tt = topk(g[km]); r[f"P@10_{sn}"] = len(topk(p[km]) & tt) / len(tt)
                r[f"n_{sn}"] = int(km.sum())
            r["spearman_clean"] = spearman(p[sets["clean"]], g[sets["clean"]])
            em_rows.append(r)
    # level
    LV = level_models(mode)
    V2LY = V2SHIFT(mode, "v2_ly") if V2SHIFT else {}
    for o, d in LV.items():
        origin = weeks[o]; t = np.arange(o + 1, o + H + 1); Y = M.W[t]; rows = [int(x) for x in t if not M.mask[x]]
        base, _, _ = excl(o, rows)
        keep = ~np.isin(dongs, list(base))
        flag = d["past_wape"] >= np.quantile(d["past_wape"][keep], 0.85)
        cs = {"baseline_v2": d["baseline_v2"], "gate x=0.40": d["gate"]}
        if o in V2LY:
            cs["v2_ly"] = V2LY[o]
            # diagnostic only (made after seeing v2_ly vs gate, 2026-12-06): gate's shape-only forecast on its switched
            # dongs, v2_ly elsewhere; not a judged candidate
            cs["v2_ly+gate (diag)"] = np.where(d["gate"] != d["baseline_v2"], d["gate"], V2LY[o])
        cs.update(cands(origin))
        old = ~np.isin(dongs, list(M.transfer_affected(o, H)))
        for name, P in cs.items():
            sel = (~M.mask[t])[:, None] & np.isfinite(d["baseline_v2"])
            Pm = np.where(sel, P, np.nan); Ym = np.where(sel, Y, np.nan)
            e13 = np.abs(np.nansum(Ym, 0) - np.nansum(Pm, 0)) / np.nansum(Ym, 0)
            wk = lambda j: 100 * float(np.nansum(np.abs(Ym - Pm)[:, j]) / np.nansum(Ym[:, j]))
            lv_rows.append({"mode": mode, "origin": origin, "candidate": name, "e13_median": float(np.median(e13[keep])),
                            "e13_within_10": float((e13[keep] <= 0.10).mean()), "wape_weekly": wk(keep), "wape_weekly_old": wk(old),
                            "e13_median_trusted": float(np.median(e13[keep & ~flag])), "e13_median_flagged": float(np.median(e13[keep & flag])),
                            "wape_trusted": wk(keep & ~flag), "wape_flagged": wk(keep & flag), "n_dongs": int(keep.sum()),
                            "gate_switched": d["switched"] if name.startswith("gate") else np.nan})
em, lv = pd.DataFrame(em_rows), pd.DataFrame(lv_rows)
em.to_csv(OUT / "emerging_by_origin.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
lv.to_csv(OUT / "level_by_origin.csv", index=False, encoding="utf-8-sig", float_format="%.5f")


def judge(df, mode, cand, champ, col, higher, margin=0.0, sp=None):
    p = df[df["mode"].eq(mode)].pivot_table(index="origin", columns="candidate", values=[col] + ([sp] if sp else [])).dropna()
    if cand not in p[col] or champ not in p[col]:
        return None
    d = (p[col][cand] - p[col][champ]).to_numpy() * (1 if higher else -1)
    lo, hi, share = mbb(d); bl = blocks(list(p.index), d)
    r = {"origins": len(d), "mean": [round(float(p[col][cand].mean()), 4), round(float(p[col][champ].mean()), 4)],
         "diff": round(float(d.mean()), 4), "origins_better_equal_worse": [int((d > 1e-9).sum()), int((abs(d) <= 1e-9).sum()), int((d < -1e-9).sum())],
         "blocks": list(bl), "bootstrap_share": round(share, 3),
         "checks": {"1_mean": bool(d.mean() >= margin) if margin else bool(d.mean() > 0), "2_bootstrap>=0.90": bool(share >= 0.90), "3_blocks": bool(bl[0] >= bl[2])}}
    if sp:
        r["checks"]["4_spearman"] = bool((p[sp][cand] - p[sp][champ]).mean() >= -0.01)
    r["replaces"] = all(r["checks"].values())
    return r


summ = {"spec": "config/common_scoring.yaml", "main_mode": "fill_lastyear",
        "emerging_mean": em.groupby(["mode", "candidate"]).mean(numeric_only=True).round(4).reset_index().to_dict(orient="records"),
        "level_mean": lv.groupby(["mode", "candidate"]).mean(numeric_only=True).round(4).reset_index().to_dict(orient="records"),
        "judgement": {}}
for mode in MODES:
    j = {}
    for c in em.candidate.unique():
        if c != "ridge v2_final":
            for col in ("P@10_clean", "P@10_clean_no_steps", "P@10_clean_no_spikes"):
                j[f"emerging|{c} vs ridge v2_final|{col}"] = judge(em, mode, c, "ridge v2_final", col, True, 0.02, "spearman_clean")
    for col in ("P@10_clean", "P@10_clean_no_steps", "P@10_clean_no_spikes"):
        j[f"emerging|ridge v2_final vs blend|{col}"] = judge(em, mode, "ridge v2_final", "blend", col, True, 0.02, "spearman_clean")
    for c in lv.candidate.unique():
        if c != "baseline_v2":
            j[f"level|{c} vs baseline_v2|e13_median"] = judge(lv, mode, c, "baseline_v2", "e13_median", False)
            j[f"level|{c} vs baseline_v2|wape_weekly (old)"] = judge(lv, mode, c, "baseline_v2", "wape_weekly", False)
    summ["judgement"][mode] = j
(OUT / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
print(em.groupby(["mode", "candidate"]).mean(numeric_only=True).round(4).to_string())
print(lv.groupby(["mode", "candidate"]).mean(numeric_only=True).round(4).to_string())
