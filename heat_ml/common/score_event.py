"""재현 request 2026-12-06 #1 (and #3 for the event candidate): champion ridge + event inputs under the release lag,
scored with the agreed metrics. 준혁 2026-12-06.

python -m heat_ml.common.score_event --peaks <B_peaks_explained.csv> --source <diagnose_source_change.json> \
    --out reports/event_ridge

Plan: config/event_type_plan_2026-12-06.yaml (jaehyun-search 88dc889, committed before results), E_event.
Scoring: a copy of 재민 src/common_score/score_common.py (jaemin 7a76143, config/common_scoring.yaml) restricted to the
main mode fill_lastyear, with these candidates:
  ridge v2_final      runs/s4_lag_fill_lastyear, blend_aligned_level (champion)
  ridge+event         runs/s4_lag_fill_lastyear_event (src/events/run_ridge_event_lag.py), blend_aligned_level
  ref_adjust          ridge standalone + step-adjusted reference, / 2 (heat_ml.common.score_shift_lag)
  ref_adjust+event    ridge+event standalone + the same step-adjusted reference, / 2
The reference does not depend on the model, so the two ref_adjust rows differ only in the ridge part (재현 #3: compare
on ref_adjust too). No refit is needed for it.
Event subsets (reported, not judged): dong-weeks with event_mult > 0 (events announced by the origin) and with
event_mult_ly > 0 (event in the year-earlier week), weekly WAPE pooled and e13 median over the dongs that have them.

Other candidates in the run_ridge_lag format can be scored the same way (재현 request #3, a_ens), e.g.
  --cand a_ens --cand-dir heat_ml/types/runs/a_ens/s4_lag_fill_lastyear --cand-cond <COND> --ref-name ref_adjust+a_ens
Only origins with a candidate file are scored; the event subsets still come from the ridge+event runs (inputs only).
"""

import argparse
import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import heat_ml.common.score_lag as SL
from heat_dl.s4 import LAG, Masked, S4Panel, spearman, topk
from src.gt_refine.panel import holiday_ref_week

from .release_lag import lag_panel, last_known_week
from .score_rule import COND, blocks, load_runs, mat, mbb
from .score_shift_lag import adjust, reference

ROOT = Path(__file__).resolve().parents[2]
MODE, H, LAM, XG = "fill_lastyear", 13, 4, 0.40
ECOND = COND + "+event"

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--peaks", required=True)
ap.add_argument("--source", required=True)
ap.add_argument("--steps", required=True, help="재민 data/processed/steps/steps.csv (jaemin branch)")
ap.add_argument("--out", type=Path, default=ROOT / "reports/event_ridge")
ap.add_argument("--cand", default="ridge+event")
ap.add_argument("--cand-dir", default=f"heat_ml/common/runs/s4_lag_{MODE}_event")
ap.add_argument("--cand-cond", default=ECOND, help="column prefix in the candidate files")
ap.add_argument("--ref-name", default="ref_adjust+event")
ap.add_argument("--plan", default="config/event_type_plan_2026-12-06.yaml (jaehyun-search 88dc889), E_event")
A = ap.parse_args()
OUT = A.out
OUT.mkdir(parents=True, exist_ok=True)

s4 = S4Panel(); M = Masked(s4); units = list(s4.units); jcols = [units.index(d) for d in M.dongs]
LH = SL.LagHistory(M); dongs = np.array(M.dongs); weeks = M.weeks; n = len(weeks)
widx = {w: i for i, w in enumerate(weeks)}
ref = lambda t: widx[pd.Timestamp(holiday_ref_week((weeks[t] - timedelta(days=6)).date())) + timedelta(days=6)]
m23 = M.W[[i for i, w in enumerate(weeks) if w.year == 2023]].mean(0)

# ---- dong exclusions (as score_common) ---------------------------------------------------------------------------
SRC39 = set(json.load(open(A.source, encoding="utf-8"))["2025-09_step_dongs_over_20pct"])
assert len(SRC39) == 39, len(SRC39)
st = pd.read_csv(A.steps, dtype={"dong": str})
STEPS = [(pd.Timestamp(w) + timedelta(days=6), d) for w, d, k in zip(st.week, st.dong, st.kind) if k in ("single", "pair")]
pk = pd.read_csv(A.peaks, dtype={"unit": str})
pk = pk[pk.explained_by.isin(["설명 안 됨", "2025-09 자료 변경 전후(행사 아님)"])]
SPIKE = {}
for d, u in zip(pd.to_datetime(pk.date), pk.unit):
    SPIKE.setdefault(d + timedelta(days=(6 - d.weekday()) % 7), set()).add(u)


def window(o):
    return weeks[max(0, o - LAG - 12)], weeks[min(n - 1, o + H)]


def excl(o, rows):
    lo, hi = window(o)
    base = set(M.transfer_affected(o, H)) | (SRC39 if hi >= pd.Timestamp("2025-09-01") else set())
    stp = {d for w, d in STEPS if lo <= w <= hi}
    spk = set().union(*[SPIKE.get(weeks[t], set()) | SPIKE.get(weeks[t - LAG], set()) for t in rows]) if rows else set()
    return base, stp, spk


# ---- forecasts -------------------------------------------------------------------------------------------------
def candidates():
    """origin -> ({candidate: 13 x 424}, event_mult 13 x 424, event_mult_ly 13 x 424)."""
    panel = lag_panel(MODE)
    base = load_runs(ROOT / f"heat_ml/common/runs/s4_lag_{MODE}")
    ev = load_runs(ROOT / f"heat_ml/common/runs/s4_lag_{MODE}_event")
    cand = load_runs(ROOT / A.cand_dir)
    out, gap = {}, 0.0
    for origin, f in base.items():
        if origin not in ev or origin not in cand:
            continue
        e, g = ev[origin], cand[origin]
        a = last_known_week(origin)
        known = panel.s4.loc[:a]
        hist = panel.corrected(origin)
        r0 = reference(hist, origin, f)
        ok = np.isfinite(r0)
        gap = max(gap, float(np.max(np.abs(r0[ok] - f.seasonal_aligned_level.to_numpy()[ok]) / np.maximum(r0[ok], 1))))
        adj, _ = adjust(hist, known, a)
        f = f.assign(ref_adj=reference(adj, origin, f))
        g = g.merge(f[["unit", "week_end", "ref_adj"]], on=["unit", "week_end"], how="left")
        part = mat(f, "ref_adj", units)
        c = {}
        for name, frame, cond, rname in (("ridge v2_final", f, COND, "ref_adjust"), (A.cand, g, A.cand_cond, A.ref_name)):
            s, bl = mat(frame, f"{cond}|standalone", units), mat(frame, f"{cond}|blend_aligned_level", units)
            ra = (s + part) / 2
            c[name] = np.where(np.isfinite(bl), bl, s)[:, jcols]
            c[rname] = np.where(np.isfinite(ra), ra, s)[:, jcols]
        out[origin] = (c, mat(e, "event_mult", units)[:, jcols], mat(e, "event_mult_ly", units)[:, jcols])
    return out, gap


def level_models():
    """baseline_v2 forecasts and past-WAPE tiers, as score_common.level_models (gate left out)."""
    L = {}
    for o in range(LAG + 12, n - H):
        T = [t for t in range(o + 1, o + H + 1) if not M.mask[t]]
        if not T:
            continue
        X, e = LH.at(o, MODE)
        L[o] = dict(M=np.nanmean(X[e - 12:e + 1], axis=0), LY=M.C[[ref(t) for t in T]], Y=M.W[T], T=T)
    ev = [o for o in L if sum(p + H <= o for p in L) >= 10]
    out = {}
    for o in ev:
        a = int(weeks.get_loc(last_known_week(weeks[o])))
        tr = [p for p in L if p + H <= a]
        D = np.vstack([(L[p]["LY"] - L[p]["M"]) / m23 for p in tr]); E = np.vstack([(L[p]["Y"] - L[p]["M"]) / m23 for p in tr])
        num, S = (D * E).sum(0), (D ** 2).sum(0); cg = num.sum() / S.sum()
        w = cg + S / (S + LAM * np.median(S)) * (num / S - cg)
        ae = sum(np.abs(L[p]["Y"] - (L[p]["M"] + w * (L[p]["LY"] - L[p]["M"]))).sum(0) for p in tr)
        ys = sum(L[p]["Y"].sum(0) for p in tr)
        d = L[o]
        B = np.full((H, len(dongs)), np.nan)
        for k, t in enumerate(d["T"]):
            B[t - o - 1] = d["M"] + w * (d["LY"][k] - d["M"])
        out[o] = dict(baseline_v2=B, past_wape=ae / ys)
    return out


# ---- scoring ---------------------------------------------------------------------------------------------------
F, ref_gap = candidates()
em_rows, lv_rows = [], []
for o in M.origins(H):
    origin = weeks[o]
    if origin not in F:
        continue
    g, _ = M.truth(o, H); X, e = LH.at(o, MODE); S = M.scored_weeks(o, H)
    preds = {"blend": SL.blend_at(M, X, e, o)}
    preds.update({k: M.predicted_change(o, H, v) for k, v in F[origin][0].items()})
    base, stp, spk = excl(o, S)
    sets = {"clean": ~np.isin(M.kdongs, list(base)), "clean_no_steps": ~np.isin(M.kdongs, list(base | stp)),
            "clean_no_spikes": ~np.isin(M.kdongs, list(base | spk))}
    for name, p in preds.items():
        r = {"origin": origin, "candidate": name}
        for sn, km in sets.items():
            tt = topk(g[km]); r[f"P@10_{sn}"] = len(topk(p[km]) & tt) / len(tt)
        r["spearman_clean"] = spearman(p[sets["clean"]], g[sets["clean"]])
        em_rows.append(r)

for o, d in level_models().items():
    origin = weeks[o]
    if origin not in F:
        continue
    cands, evm, evly = F[origin]
    t = np.arange(o + 1, o + H + 1); Y = M.W[t]; rows = [int(x) for x in t if not M.mask[x]]
    base, _, _ = excl(o, rows)
    keep = ~np.isin(dongs, list(base))
    flag = d["past_wape"] >= np.quantile(d["past_wape"][keep], 0.85)
    sel = (~M.mask[t])[:, None] & np.isfinite(d["baseline_v2"]) & keep[None, :]
    cs = {"baseline_v2": d["baseline_v2"], **cands}
    for name, P in cs.items():
        Pm = np.where(sel, P, np.nan); Ym = np.where(sel, Y, np.nan)
        e13 = np.abs(np.nansum(Ym, 0) - np.nansum(Pm, 0)) / np.nansum(Ym, 0)
        wk = lambda m: 100 * float(np.nansum(np.abs(Ym - Pm)[m]) / np.nansum(Ym[m]))
        r = {"origin": origin, "candidate": name, "e13_median": float(np.median(e13[keep])),
             "e13_within_10": float((e13[keep] <= 0.10).mean()), "wape_weekly": wk(sel),
             "e13_median_trusted": float(np.median(e13[keep & ~flag])), "e13_median_flagged": float(np.median(e13[keep & flag]))}
        for tag, ind in (("event", evm > 0), ("event_ly", evly > 0)):
            cell = sel & ind
            r[f"n_cells_{tag}"] = int(cell.sum())
            r[f"wape_{tag}_abs"] = float(np.abs(Y - P)[cell].sum()); r[f"wape_{tag}_y"] = float(Y[cell].sum())
            dj = cell.any(0)
            if tag == "event" and dj.any():
                ee = np.abs(np.where(cell, Y, 0).sum(0) - np.where(cell, P, 0).sum(0)) / np.where(cell, Y, 0).sum(0)
                r["e13_median_event"] = float(np.median(ee[dj]))
        lv_rows.append(r)

em, lv = pd.DataFrame(em_rows), pd.DataFrame(lv_rows)
em.to_csv(OUT / "emerging_by_origin.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
lv.to_csv(OUT / "level_by_origin.csv", index=False, encoding="utf-8-sig", float_format="%.5f")


def judge(df, cand, champ, col, higher, margin=0.0, sp=None):
    p = df.pivot_table(index="origin", columns="candidate", values=[col] + ([sp] if sp else [])).dropna()
    d = (p[col][cand] - p[col][champ]).to_numpy() * (1 if higher else -1)
    lo, hi, share = mbb(d); bl = blocks(list(p.index), d)
    r = {"origins": len(d), "mean": [round(float(p[col][cand].mean()), 4), round(float(p[col][champ].mean()), 4)],
         "diff": round(float(d.mean()), 4),
         "origins_better_equal_worse": [int((d > 1e-9).sum()), int((abs(d) <= 1e-9).sum()), int((d < -1e-9).sum())],
         "blocks": list(bl), "bootstrap_share": round(share, 3),
         "checks": {"1_mean": bool(d.mean() >= margin) if margin else bool(d.mean() > 0),
                    "2_bootstrap>=0.90": bool(share >= 0.90), "3_blocks": bool(bl[0] >= bl[2])}}
    if sp:
        r["checks"]["4_spearman"] = bool((p[sp][cand] - p[sp][champ]).mean() >= -0.01)
    r["replaces"] = all(r["checks"].values())
    return r


pooled = {}
for tag in ("event", "event_ly"):
    s = lv.groupby("candidate")[[f"wape_{tag}_abs", f"wape_{tag}_y"]].sum()
    pooled[tag] = (100 * s.iloc[:, 0] / s.iloc[:, 1]).round(3).to_dict()
pairs = [(A.cand, "ridge v2_final"), (A.ref_name, "ref_adjust")]
summ = {"plan": A.plan, "mode": MODE, "candidate_dir": A.cand_dir,
        "scoring": "재민 score_common.py (jaemin 7a76143) metrics, fill_lastyear only",
        "check_reference_rebuild_max_rel_gap": ref_gap,
        "emerging_mean": em.groupby("candidate").mean(numeric_only=True).round(4).to_dict(orient="index"),
        "level_mean": lv.groupby("candidate")[["e13_median", "e13_within_10", "wape_weekly", "e13_median_trusted",
                                               "e13_median_flagged", "e13_median_event"]].mean().round(4).to_dict(orient="index"),
        "event_cells_pooled_weekly_wape": pooled,
        "event_cells_per_origin_mean": lv.loc[lv.candidate.eq("baseline_v2"), ["n_cells_event", "n_cells_event_ly"]].mean().round(1).to_dict(),
        "judgement": {}}
for cand, champ in pairs:
    for col in ("P@10_clean", "P@10_clean_no_steps", "P@10_clean_no_spikes"):
        summ["judgement"][f"emerging|{cand} vs {champ}|{col}"] = judge(em, cand, champ, col, True, 0.02, "spearman_clean")
    summ["judgement"][f"level|{cand} vs {champ}|e13_median"] = judge(lv, cand, champ, "e13_median", False)
    summ["judgement"][f"level|{cand} vs {champ}|wape_weekly"] = judge(lv, cand, champ, "wape_weekly", False)
for cand in (A.cand, A.ref_name):
    summ["judgement"][f"emerging|{cand} vs blend|P@10_clean"] = judge(em, cand, "blend", "P@10_clean", True, 0.02, "spearman_clean")
    summ["judgement"][f"level|{cand} vs baseline_v2|e13_median"] = judge(lv, cand, "baseline_v2", "e13_median", False)
(OUT / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
print(json.dumps({k: summ[k] for k in ("check_reference_rebuild_max_rel_gap", "emerging_mean", "level_mean",
                                        "event_cells_pooled_weekly_wape", "event_cells_per_origin_mean")},
                 ensure_ascii=False, indent=1, default=str))
for k, v in summ["judgement"].items():
    print(k, v["mean"], v["diff"], v["origins_better_equal_worse"], v["blocks"], v["bootstrap_share"], v["replaces"])
