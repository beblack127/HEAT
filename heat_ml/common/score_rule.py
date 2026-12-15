"""Check 준혁 ridge (v2_final) against config/selection_rule.yaml (재민, 2026-11-30), team common setting.

python -m heat_ml.common.score_rule --runs heat_ml/common/runs --out reports/ml_common
python -m heat_ml.common.score_rule --runs heat_ml/common/runs --out reports/ml_common/models/NAME --model NAME

New models (--model NAME, repeatable; run by heat_ml.common.run_model into runs/models/NAME/<correction>/):
  two candidates each, "NAME" (blend_aligned_level, as ridge v2_final) and "NAME standalone". Emerging: the rule
  against blend (summary "emerging", plus check 0: all 34 origins present) and the same checks against ridge v2_final,
  the current emerging method (summary "emerging_vs_ridge"; information for the team, not part of the rule). Level:
  scored against baseline_v2 when all 40 pool origins under S4 exist, else listed in "level_missing".
  Without --model the output is the ridge-only check of REPORT_2026-11-30.md, unchanged.

Emerging (13 weeks, 34 masked origins, 318 size-floor dongs, 재민 truth() via heat_dl.s4.Masked):
  candidate = ridge forecasts -> predicted share change on the same masked weeks (heat_dl.s4.predicted_change).
  baseline  = blend (change_4w + 0.25 x base step). Under S4 it is recomputed here (equals 재민/경호 to 1e-4);
              under none, /1.52 and per-dong it is taken from 재민 reports/masked[/notransfer]/scores_by_origin.csv
              (his per-dong correction; the ridge per-dong run uses 준혁 daily_jan_did, the closest one).
  Rule: (1) mean P@10 > blend, (2) moving block bootstrap (block 13 origins, circular, 10000 draws, seed 0) share of
  mean(P@10 diff) > 0 >= 0.90, (3) 13-week date blocks won >= lost, (4) mean spearman >= blend - 0.01,
  (5) same sign of the mean P@10 diff under >= 3 of 4 corrections. Main = notransfer (rule: transfer dongs excluded).
Level (13 weeks, 40 origins 2024-09-01..2025-06-01 Sunday keys = 재민 2024-08-26..2025-05-26 Monday keys):
  baseline_v2 = recent 13-week mean + w_j (holiday-aligned same week last year - mean), w_j pooled with lam = 4,
  walk-forward on earlier origins whose 13 weeks ended (at least 10), S4 input, raw truth, anomaly weeks not scored
  (재민 src/site_prep/run_uncertainty.py 'aligned', translated to Sunday keys).
  candidates: ridge v2_final (blend_aligned_level), ridge standalone, ridge+v2 = (ridge standalone + baseline_v2) / 2.
  WAPE per origin = sum|y - yhat| / sum y over scored dong-weeks; rule: mean WAPE lower, bootstrap share >= 0.90,
  13-week blocks won >= lost. Dong sets: 424 (재민's set, all units with a baseline_v2 forecast) and 416 common.
"""

import argparse
import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from heat_dl.s4 import LAG, Masked, S4Panel, common_416, spearman, topk
from src.gt_refine.panel import holiday_ref_week

COND = "ridge|base_lag0_aligned+holiday+festival_sens+semester+semester_amp"
H, LAM, B = 13, 4, 10000
CORR = {"s4": "S4", "none": "none", "legacy": "midterm /1.52", "daily_jan_did": "per-dong"}
ROOT = Path(__file__).resolve().parents[2]


def load_runs(path, prefix="ridge"):
    out = {}
    for f in sorted(path.glob(f"{prefix}_*.csv.gz")):
        d = pd.read_csv(f, dtype={"unit": str}, parse_dates=["origin", "week_end"])
        out[d.origin.iloc[0]] = d
    return out


def mat(frame, col, units):
    return frame.pivot(index="h", columns="unit", values=col).reindex(columns=units).to_numpy(dtype="float64")


def mbb(d, L=13, seed=0):
    rng = np.random.default_rng(seed)
    n = len(d)
    k = int(np.ceil(n / L))
    idx = (rng.integers(0, n, size=(B, k))[:, :, None] + np.arange(L)) % n
    means = d[idx.reshape(B, -1)[:, :n]].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)), float((means > 0).mean())


def blocks(dates, d):
    d0 = dates[0]
    blk = np.array([(x - d0).days // 7 // H for x in dates])
    bm = np.array([d[blk == b].mean() for b in sorted(set(blk))])
    return int((bm > 1e-9).sum()), int((np.abs(bm) <= 1e-9).sum()), int((bm < -1e-9).sum())


def baseline_v2(M):
    """{origin index: (13 x 424) forecast, NaN rows for masked weeks} — 재민 aligned baseline_v2."""
    weeks, C, W = M.weeks, M.C, M.W
    n = len(weeks)
    widx = {w: i for i, w in enumerate(weeks)}
    ref = lambda t: widx[pd.Timestamp(holiday_ref_week((weeks[t] - timedelta(days=6)).date())) + timedelta(days=6)]
    m23 = W[[i for i, w in enumerate(weeks) if w.year == 2023]].mean(0)
    L = {}
    for o in range(LAG + 12, n - H):
        T = [t for t in range(o + 1, o + H + 1) if not M.mask[t]]
        if T:
            L[o] = (C[o - 12:o + 1].mean(0), C[[ref(t) for t in T]], W[T], T)
    ev = [o for o in L if sum(p + H <= o for p in L) >= 10]
    out = {}
    for o in ev:
        tr = [p for p in L if p + H <= o]
        D = np.vstack([(L[p][1] - L[p][0]) / m23 for p in tr])
        E = np.vstack([(L[p][2] - L[p][0]) / m23 for p in tr])
        num, S = (D * E).sum(0), (D ** 2).sum(0)
        cg = num.sum() / S.sum()
        w = cg + S / (S + LAM * np.median(S)) * (num / S - cg)
        Mo = L[o][0]
        F = np.full((H, len(Mo)), np.nan)
        for t in L[o][3]:                                   # masked weeks stay NaN (not scored)
            F[t - o - 1] = Mo + w * (C[ref(t)] - Mo)
        out[o] = F
    return out


def candidates(runs, models):
    """label -> (directory holding <correction>/ subfolders, file prefix, forecast column)."""
    out = {"ridge v2_final": (runs, "ridge", f"{COND}|blend_aligned_level"),
           "ridge standalone": (runs, "ridge", f"{COND}|standalone")}
    for name in models:
        if not (runs / "models" / name).is_dir():
            raise FileNotFoundError(f"No runs for {name}: run heat_ml.common.run_model --model {name} first.")
        out[name] = (runs / "models" / name, name, "blend_aligned_level")
        out[f"{name} standalone"] = (runs / "models" / name, name, "standalone")
    return out


def emerging(M, cands, units, jcols, jaemin):
    rows = []
    origins = M.origins(H)
    for corr, label in CORR.items():
        cache = {}
        for base, prefix, _ in cands.values():
            if (base, prefix) not in cache:
                cache[base, prefix] = load_runs(base / corr, prefix)
        ml = cache[cands["ridge v2_final"][0], "ridge"]
        for o in origins:
            origin = M.weeks[o]
            if origin not in ml:
                continue
            g, _ = M.truth(o, H)
            preds = {}
            for name, (base, prefix, col) in cands.items():
                runs_c = cache[base, prefix]
                if origin in runs_c:
                    preds[name] = M.predicted_change(o, H, mat(runs_c[origin], col, units)[:, jcols])
            if corr == "s4":
                preds["blend"] = M.baselines(o, H)["blend(4주 변화+0.25×기저 단계)"]
            affected = M.transfer_affected(o, H)
            for tr, km in (("with_transfer", np.ones(len(g), bool)), ("notransfer", ~np.isin(M.kdongs, list(affected)))):
                gg, tt = g[km], topk(g[km])
                for name, p in preds.items():
                    rows.append({"correction": label, "transfer": tr, "origin": origin, "candidate": name,
                                 "P@10": len(topk(p[km]) & tt) / len(tt), "spearman": spearman(p[km], gg)})
                if corr != "s4":                             # 재민's blend under this correction (Monday key)
                    j = jaemin[tr]
                    r = j.loc[j.correction.eq(label) & j.origin.eq(origin - timedelta(days=6))]
                    if len(r) != 1:
                        raise ValueError(f"재민 blend missing: {label} {origin.date()} {tr}")
                    rows.append({"correction": label, "transfer": tr, "origin": origin, "candidate": "blend",
                                 "P@10": float(r["emerging_P@10"].iloc[0]), "spearman": float(r.spearman.iloc[0])})
    return pd.DataFrame(rows)


def rule_emerging(em, candidate, reference="blend", expected=None):
    """The emerging rule for candidate vs reference (blend in the rule). expected: origins that must all be present
    (check 0; given for new models only, so the ridge-only summary keeps its keys)."""
    res = {}
    for tr in ("notransfer", "with_transfer"):
        part = em.loc[em.transfer.eq(tr)]
        signs, per = {}, {}
        for label in CORR.values():
            sub = part.loc[part.correction.eq(label)]
            if candidate not in set(sub.candidate):
                continue
            p = sub.pivot_table(index="origin", columns="candidate", values=["P@10", "spearman"])
            p = p.dropna()
            d = (p["P@10"][candidate] - p["P@10"][reference]).to_numpy()
            ds = (p["spearman"][candidate] - p["spearman"][reference]).to_numpy()
            lo, hi, share = mbb(d)
            per[label] = {"origins": len(d), "P@10": [round(float(p["P@10"][candidate].mean()), 4), round(float(p["P@10"][reference].mean()), 4)],
                          "spearman": [round(float(p["spearman"][candidate].mean()), 4), round(float(p["spearman"][reference].mean()), 4)],
                          "P@10_origins_better_equal_worse": [int((d > 1e-9).sum()), int((abs(d) <= 1e-9).sum()), int((d < -1e-9).sum())],
                          "P@10_blocks_better_equal_worse": blocks(list(p.index), d),
                          "bootstrap_95": [round(lo, 4), round(hi, 4)], "bootstrap_share_above_0": round(share, 3),
                          "spearman_diff": round(float(ds.mean()), 4)}
            signs[label] = np.sign(d.mean())
        s4 = per["S4"]
        checks = {} if expected is None else {"0_all_origins": bool(s4["origins"] == expected)}
        checks |= {"1_mean_P@10_higher": bool(s4["P@10"][0] > s4["P@10"][1]),
                  "2_bootstrap_share>=0.90": bool(s4["bootstrap_share_above_0"] >= 0.90),
                  "3_blocks_won>=lost": bool(s4["P@10_blocks_better_equal_worse"][0] >= s4["P@10_blocks_better_equal_worse"][2]),
                  "4_spearman_not_lower_by_0.01": bool(s4["spearman_diff"] >= -0.01),
                  "5_same_sign_>=3_of_4": bool(sum(v > 0 for v in signs.values()) >= 3) if len(signs) == 4 else None}
        res[tr] = {"by_correction": per, "checks": checks,
                   ("replaces_blend" if reference == "blend" else f"beats_{reference}"): all(v is True for v in checks.values())}
    return res


def level(M, cands, panel_units, v2):
    """WAPE rows for baseline_v2, ridge (required at all origins) and each new model with all origins under S4."""
    runs = cands["ridge v2_final"][0]
    ml = load_runs(runs / "s4")
    extra, missing = {}, {}
    for name, (base, prefix, col) in cands.items():
        if prefix == "ridge":
            continue
        got = load_runs(base / "s4", prefix)
        lack = [str(M.weeks[o].date()) for o in v2 if M.weeks[o] not in got]
        if lack:
            missing[name] = lack
        else:
            extra[name] = (got, col)
    raw = M.W
    dongs = M.dongs
    jcols = [panel_units.index(d) for d in dongs]
    c416 = np.isin(dongs, common_416())
    rows = []
    for o, F in v2.items():
        origin = M.weeks[o]
        if origin not in ml:
            raise ValueError(f"ridge S4 missing at level origin {origin.date()}")
        t = np.arange(o + 1, o + H + 1)
        Y = raw[t]
        wk = ~M.mask[t]
        rv2 = mat(ml[origin], f"{COND}|blend_aligned_level", panel_units)[:, jcols]
        rst = mat(ml[origin], f"{COND}|standalone", panel_units)[:, jcols]
        cands = {"baseline_v2": F, "ridge v2_final": rv2, "ridge standalone": rst, "ridge+v2": (rst + F) / 2}
        for name, (got, col) in extra.items():
            cands[name] = mat(got[origin], col, panel_units)[:, jcols]
        affected = M.transfer_affected(o, H)
        notr = ~np.isin(dongs, list(affected))
        for dset, dm in (("424", np.ones(len(dongs), bool)), ("416", c416)):
            for tr, tm in (("with_transfer", np.ones(len(dongs), bool)), ("notransfer", notr)):
                sel = wk[:, None] & (dm & tm)[None, :] & np.isfinite(F)
                for name, P in cands.items():
                    rows.append({"dongs": dset, "transfer": tr, "origin": origin, "candidate": name,
                                 "abs_err": float(np.abs(Y - P)[sel].sum()), "actual": float(Y[sel].sum())})
    lv = pd.DataFrame(rows)
    lv["wape"] = 100 * lv.abs_err / lv.actual
    return lv, missing


def rule_level(lv):
    res = {}
    for (dset, tr), part in lv.groupby(["dongs", "transfer"]):
        p = part.pivot_table(index="origin", columns="candidate", values="wape")
        pooled = part.groupby("candidate").apply(lambda x: 100 * x.abs_err.sum() / x.actual.sum())
        out = {"origins": len(p), "mean_wape": {c: round(float(p[c].mean()), 3) for c in p},
               "pooled_wape": {c: round(float(v), 3) for c, v in pooled.items()}}
        for c in p:
            if c == "baseline_v2":
                continue
            d = (p["baseline_v2"] - p[c]).to_numpy()       # > 0: candidate better
            lo, hi, share = mbb(d)
            bl = blocks(list(p.index), d)
            out[c] = {"mean_wape_diff_vs_v2": round(float(-d.mean()), 3),
                      "origins_better_equal_worse": [int((d > 1e-9).sum()), int((abs(d) <= 1e-9).sum()), int((d < -1e-9).sum())],
                      "blocks_better_equal_worse": bl, "bootstrap_95": [round(lo, 3), round(hi, 3)],
                      "bootstrap_share_above_0": round(share, 3),
                      "replaces_baseline_v2": bool(d.mean() > 0 and share >= 0.90 and bl[0] >= bl[2])}
        res[f"{dset}|{tr}"] = out
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", action="append", default=[], help="new model in runs/models/NAME (repeatable)")
    args = ap.parse_args()
    cands = candidates(args.runs, args.model)
    args.out.mkdir(parents=True, exist_ok=True)
    panel = S4Panel()
    M = Masked(panel)
    units = list(panel.units)
    jcols = [units.index(d) for d in M.dongs]
    jaemin = {}
    for tr, sub in (("with_transfer", ""), ("notransfer", "notransfer/")):
        j = pd.read_csv(ROOT / f"reports/masked/{sub}scores_by_origin.csv", parse_dates=["origin"])
        jaemin[tr] = j.loc[j.h.eq(H) & j.group.eq("to_2025_08") & j.method.eq("blend")]
    em = emerging(M, cands, units, jcols, jaemin)
    em.to_csv(args.out / "emerging_by_origin.csv", index=False, encoding="utf-8-sig")
    # sanity: blend recomputed under S4 must equal 재민's S4 numbers
    js4 = jaemin["with_transfer"].loc[jaemin["with_transfer"].correction.eq("S4")].set_index("origin")["emerging_P@10"]
    mine = em.loc[em.correction.eq("S4") & em.transfer.eq("with_transfer") & em.candidate.eq("blend")].set_index("origin")["P@10"]
    mine.index = mine.index - timedelta(days=6)
    gap = float((mine - js4.reindex(mine.index)).abs().max())
    v2 = baseline_v2(M)
    lv, level_missing = level(M, cands, units, v2)
    lv.to_csv(args.out / "level_by_origin.csv", index=False, encoding="utf-8-sig")
    summary = {"sanity_blend_S4_max_abs_gap_vs_jaemin": gap,
               "level_origins": [str(M.weeks[min(v2)].date()), str(M.weeks[max(v2)].date()), len(v2)],
               "emerging": {c: rule_emerging(em, c) for c in ("ridge v2_final", "ridge standalone")},
               "level": rule_level(lv)}
    if args.model:
        new = [c for c in cands if c not in ("ridge v2_final", "ridge standalone")]
        n = len(M.origins(H))
        summary["emerging"] |= {c: rule_emerging(em, c, expected=n) for c in new}
        summary["emerging_vs_ridge"] = {c: rule_emerging(em, c, "ridge v2_final", expected=n) for c in new}
        summary["level_missing"] = level_missing
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
