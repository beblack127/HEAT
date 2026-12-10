"""2026 final test (config/final_test_2026.yaml): run the champions and challengers once, apply the frozen rules.

  python -m heat_ml.common.final_test run   --tag test2026 [--model ridge|lightgbm|fourier] [--shard 0/4] [--only 2026-03-22]
  python -m heat_ml.common.final_test score --tag test2026

run once per model: ridge (champion and ref_adjust), lightgbm and fourier (inputs of 재현's experiment 4 routed model).

For the test set HEAT_S4_TARGET=<table from build_target_2026.py> and HEAT_DATA_END=2026-10-25 before BOTH steps
(heat_dl.s4 reads them at import). Without them nothing past 2025-08-31 is read.

Rehearsal on 2025 (same code, no 2025-09+ data): --tag rehearsal2025 scores 재민's 34 masked / 40 level origins with the
saved ridge runs (heat_ml/common/runs/s4_lag_fill_lastyear) and must reproduce the 2025 numbers (재민 jaemin 48a513b,
준혁 reports/event_ridge): P@10 clean ridge 0.5423 / blend 0.5165 / ref_adjust 0.5432; e13 baseline_v2 0.0505,
gate 0.0504, v2_ly 0.0500. `run --tag rehearsal2025 --only <2025 origin>` reruns one ridge origin to compare with the
saved file.

Candidates (13 x 424 forecasts per origin, release lag fill_lastyear):
  emerging  champion ridge v2_final (blend_aligned_level); challenger ref_adjust; baselines blend, random 0.10
  level     champion baseline_v2; challenger v2_ly+gate (gate dongs: gate's shape forecast, others v2_ly, as 재민
            score_common 'v2_ly+gate'); also gate, v2_ly, ridge v2_final, ref_adjust (reported, not judged);
            baselines last year same week (holiday aligned), Naive (last published week)
  both      second challenger 'exp4 routed': 재현's experiment 4 type routing (config/type_routing_assignment.yaml,
            jaehyun-search 972e509). Per origin, each dong takes the forecast of the model assigned to its cause type
            (data/processed/types/cause_types_by_origin.csv, computed without mobility data) and the area champion
            where that model has no forecast (src.gt_types.routing.apply_assignment). Models: ridge v2_final,
            baseline_v2, v2_ly, fourier (재현 M5), lightgbm_blend = (lightgbm standalone + ly_level) / 2 (M7).
            Rehearsal must reproduce 재현's reports/types_exp4/routing_judge_B.json (P@10 0.5386, e13 0.0499).
Two challengers per area: each is judged against the champion alone with bootstrap >= bootstrap_min_two (0.95);
if both pass, the larger improvement on the main metric wins.
Scoring follows config/common_scoring.yaml (jaemin 7a76143): clean dong sets (transfer dongs per origin and the 39
source-change dongs once the window reaches 2025-09), 재민 masked truth (heat_dl.s4.Masked), e13 = 13-week mean error
per dong, median over dongs, mean over origins. The 'no steps' / 'no spikes' emerging variants are not computed: their
lists (steps.csv, B_peaks_explained.csv) end in 2025 and making new ones would mean reading 2026.
Extra secondary metrics (relative MAE, shape, scheduled-shape error, in/out dongs) come from 재민's function module
and 재현's PR when they land; this file computes the judged metrics and the main-table ones it can.
"""

import argparse
import json
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import heat_ml.common.score_lag as SL
from heat_dl.s4 import DATA_END, LAG, Masked, S4Panel, spearman, topk
from src.gt_refine.panel import holiday_ref_week

from .release_lag import check_calendar, forecast_lag, lag_panel, last_known_week
from .run_ridge import CONDITION, POOL40
from .score_rule import COND, blocks, load_runs, mat
from .score_shift_lag import adjust, reference
from .score_v2_shift import make as v2_make
from src.gt_types.routing import NAMES as TYPE_NAMES, apply_assignment

ROOT = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load(open(ROOT / "config/final_test_2026.yaml", encoding="utf-8"))["machine"]
H, MODE, LAM, XG = CFG["horizon"], CFG["mode"], CFG["lam"], CFG["gate_x"]
NAME = f"ridge|{CONDITION}"
KEYS = ["origin", "unit", "week_end"]
REHEARSAL = "rehearsal2025"
ROUTE = yaml.safe_load(open(ROOT / CFG["routing"]["assignment"], encoding="utf-8"))
EXP4 = "exp4 routed"
# saved 2025 runs used by the rehearsal (same origins as 재현's experiment 4: masked13 + pool40)
SAVED_2025 = {"lightgbm": ROOT / "heat_ml/ml/runs/lightgbm/s4_lag_fill_lastyear",
              "fourier": ROOT / "heat_ml/stat/runs/fourier/s4_lag_fill_lastyear"}


def out_dir(tag):
    return ROOT / "heat_ml/final" / tag


def test_origins():
    lo, hi = map(pd.Timestamp, CFG["origins"])
    return list(pd.date_range(lo, hi, freq="W-SUN"))


def check_data_end(tag):
    want = pd.Timestamp(CFG["data_end"]) if tag != REHEARSAL else pd.Timestamp("2025-08-31")
    if DATA_END != want:
        raise SystemExit(f"{tag}: HEAT_DATA_END is {DATA_END.date()}, expected {want.date()} (set it before running)")


# ---- run -------------------------------------------------------------------------------------------------------
def run(args):
    check_data_end(args.tag)
    check_calendar()
    out = run_dir(args.tag, args.model)
    out.mkdir(parents=True, exist_ok=True)
    origins = [pd.Timestamp(args.only)] if args.only else test_origins()
    if args.tag == REHEARSAL and not args.only:
        raise SystemExit("rehearsal: score reuses the saved 2025 runs; use --only <origin> to rerun one for a check")
    k, n = map(int, args.shard.split("/"))
    todo = [o for o in origins[k::n] if not (out / f"ridge_{o.date()}.csv.gz").is_file()]
    if not todo:
        return
    panel = lag_panel(MODE)
    for origin in todo:
        if origin + timedelta(weeks=H) > DATA_END:
            raise SystemExit(f"{origin.date()}: target weeks pass the data end {DATA_END.date()}")
        if args.model != "ridge":
            run_other(panel, origin, args.model, out)
            continue
        t0 = time.time()
        pred, future, audit = forecast_lag(panel, origin, CONDITION)
        if pd.Timestamp(audit["last_label"]) > pd.Timestamp(audit["known_week"]):
            raise AssertionError(f"{origin.date()}: training label after the last published week")
        wide = future[[*KEYS, "h", "y", "seasonal", "seasonal_aligned_level"]].copy()
        wide[f"{NAME}|standalone"] = pred
        wide[f"{NAME}|blend"] = (pred + wide.seasonal.to_numpy()) / 2
        wide[f"{NAME}|blend_aligned_level"] = (pred + wide.seasonal_aligned_level.to_numpy()) / 2
        path = out / f"ridge_{origin.date()}.csv.gz"
        tmp = path.with_suffix(".tmp.gz")
        wide.to_csv(tmp, index=False, compression="gzip")
        tmp.replace(path)
        audit.update(mode=MODE, seconds=round(time.time() - t0, 1), data_end=str(DATA_END.date()))
        (out / f"ridge_{origin.date()}.json").write_text(json.dumps(audit, default=str))
        print(origin.date(), audit, flush=True)


def run_dir(tag, model):
    return out_dir(tag) / ("runs" if model == "ridge" else f"runs_{model}")


def run_other(panel, origin, model, out):
    """재현's experiment 4 inputs, same code as src.gt_types.run_ml_lag / run_stat_models (only the origins differ)."""
    t0 = time.time()
    if model == "lightgbm":
        from src.gt_types.run_ml_lag import KEYS as MK, forecast
        pred, future, audit = forecast(panel, origin, "lightgbm")
        frame = future[MK].copy()
        frame["pred"] = pred
    else:
        from src.gt_types.run_stat_models import run_origin
        res, fails = run_origin(panel, origin)
        frame = res["fourier"]
        audit = {"fails": fails["fourier"], "known_week": str(last_known_week(origin).date()),
                 "history": "panel.corrected(origin): published to known_week, later weeks fill_lastyear"}
    if not np.isfinite(frame.pred).all():
        raise AssertionError(f"{model} {origin.date()}: non-finite forecasts")
    if "last_label" in audit and pd.Timestamp(audit["last_label"]) > pd.Timestamp(audit["known_week"]):
        raise AssertionError(f"{model} {origin.date()}: training label after the last published week")
    path = out / f"ridge_{origin.date()}.csv.gz"
    tmp = path.with_suffix(".tmp.gz")
    frame.to_csv(tmp, index=False, compression="gzip")
    tmp.replace(path)
    audit.update(model=model, mode=MODE, seconds=round(time.time() - t0, 1), data_end=str(DATA_END.date()))
    (out / f"ridge_{origin.date()}.json").write_text(json.dumps(audit, default=str))
    print(model, origin.date(), audit, flush=True)


# ---- score: forecasts ------------------------------------------------------------------------------------------
class Ctx:
    def __init__(self):
        self.s4 = S4Panel()
        self.M = M = Masked(self.s4)
        self.units = list(self.s4.units)
        self.jcols = [self.units.index(d) for d in M.dongs]
        self.LH = SL.LagHistory(M)
        self.dongs = np.array(M.dongs)
        self.weeks, self.n = M.weeks, M.n
        widx = {w: i for i, w in enumerate(self.weeks)}
        self.ref = lambda t: widx[pd.Timestamp(holiday_ref_week((self.weeks[t] - timedelta(days=6)).date())) + timedelta(days=6)]
        self.m23 = M.W[[i for i, w in enumerate(self.weeks) if w.year == 2023]].mean(0)
        self.src39 = set(json.load(open(ROOT / CFG["source_dongs"], encoding="utf-8"))["2025-09_step_dongs_over_20pct"])
        assert len(self.src39) == 39

    def excluded(self, o):
        """Dongs dropped at origin o: transfer dongs in o-LAG-12..o+H and the 39 once that window reaches 2025-09."""
        hi = self.weeks[min(self.n - 1, o + H)]
        return set(self.M.transfer_affected(o, H)) | (self.src39 if hi >= pd.Timestamp("2025-09-01") else set())


def ridge_candidates(c, runs):
    """origin -> {ridge v2_final, ref_adjust}: 13 x 424 (as score_event / score_shift_lag)."""
    panel = lag_panel(MODE)
    out = {}
    for origin, f in runs.items():
        a = last_known_week(origin)
        hist = panel.corrected(origin)
        r0 = reference(hist, origin, f)
        ok = np.isfinite(r0)
        gap = np.abs(r0[ok] - f.seasonal_aligned_level.to_numpy()[ok]) / np.maximum(r0[ok], 1)
        if gap.size and gap.max() > 1e-6:
            raise ValueError(f"{origin.date()}: rebuilt reference differs from the run ({gap.max():.2e})")
        adj, _ = adjust(hist, panel.s4.loc[:a], a)
        part = mat(f.assign(ref_adj=reference(adj, origin, f)), "ref_adj", c.units)
        s, bl = mat(f, f"{COND}|standalone", c.units), mat(f, f"{COND}|blend_aligned_level", c.units)
        ra = (s + part) / 2
        out[origin] = {"ridge v2_final": np.where(np.isfinite(bl), bl, s)[:, c.jcols],
                       "ref_adjust": np.where(np.isfinite(ra), ra, s)[:, c.jcols]}
    return out


def level_candidates(c):
    """origin index -> dict of 13 x 424 forecasts (NaN on masked weeks) + past-WAPE tiers.
    baseline_v2 and gate as 재민 score_common.level_models (jaemin 48a513b), v2_ly from score_v2_shift.make."""
    M, LH, ref, m23 = c.M, c.LH, c.ref, c.m23
    L = {}
    for o in range(LAG + 12, c.n - H):
        T = [t for t in range(o + 1, o + H + 1) if not M.mask[t]]
        if not T:
            continue
        X, e = LH.at(o, MODE)
        L[o] = dict(M=np.nanmean(X[e - 12:e + 1], axis=0), LY=M.C[[ref(t) for t in T]], Y=M.W[T], T=T,
                    LYM=M.C[o - 12 - LAG:o + 1 - LAG].mean(0))
    v2ly = v2_make(c.s4, M, LH)[0](MODE, "v2_ly")
    ev = [o for o in L if sum(p + H <= o for p in L) >= 10]
    out = {}
    for o in ev:
        ia = int(c.weeks.get_loc(last_known_week(c.weeks[o])))
        tr = [p for p in L if p + H <= ia]

        def fitw(key):
            D = np.vstack([(L[p]["LY"] - L[p][key]) / m23 for p in tr])
            E = np.vstack([(L[p]["Y"] - L[p]["M"]) / m23 for p in tr])
            num, S = (D * E).sum(0), (D ** 2).sum(0)
            cg = num.sum() / S.sum()
            return cg + S / (S + LAM * np.median(S)) * (num / S - cg)

        w, w2 = fitw("M"), fitw("LYM")
        ae = sum(np.abs(L[p]["Y"] - (L[p]["M"] + w * (L[p]["LY"] - L[p]["M"]))).sum(0) for p in tr)
        ys = sum(L[p]["Y"].sum(0) for p in tr)
        d = L[o]
        lr = np.log(d["M"] / d["LYM"])
        g = np.abs(lr - np.median(lr)) > XG
        B = np.full((H, len(c.dongs)), np.nan)
        G, LY, NV = B.copy(), B.copy(), B.copy()
        for k, t in enumerate(d["T"]):
            b = d["M"] + w * (d["LY"][k] - d["M"])
            s = d["M"] * (d["LY"][k] / d["LYM"]) ** np.clip(w2, 0, 1.5)
            B[t - o - 1], G[t - o - 1], LY[t - o - 1] = b, np.where(g, s, b), d["LY"][k]
            NV[t - o - 1] = M.C[ia]
        V = v2ly[o]
        out[o] = {"forecasts": {"baseline_v2": B, "v2_ly+gate": np.where(G != B, G, V), "gate x=0.40": G, "v2_ly": V,
                                "last year same week": LY, "naive (last published week)": NV},
                  "past_wape": ae / ys, "gate_share": float(g.mean())}
    return out


def load_types():
    t = pd.read_csv(ROOT / CFG["routing"]["types"], dtype={"unit": str}, parse_dates=["origin"])
    t["type"] = t.ctype.map(TYPE_NAMES)
    if t.type.isna().any():
        raise ValueError("unknown cause type code")
    return {o: g.set_index("unit").type for o, g in t.groupby("origin")}


def add_routed(c, R, LV, runs, other):
    """Adds 'exp4 routed (emerging)' / 'exp4 routed (level)' to R[origin] (13 x 424, c.dongs order).
    Champion where the assigned model has no forecast at that origin (as 재현's routing.py)."""
    tmap = load_types()
    n = 0
    for origin, f in runs.items():
        if origin not in R:
            continue
        if origin not in tmap:
            raise ValueError(f"{origin.date()}: no cause types")
        ty = tmap[origin].reindex(c.dongs)
        if ty.isna().any():
            raise ValueError(f"{origin.date()}: {int(ty.isna().sum())} dongs without a cause type")
        P = {"ridge v2_final": R[origin]["ridge v2_final"]}
        lyl = mat(f, "seasonal_aligned_level", c.units)[:, c.jcols]
        if origin in other["fourier"]:
            P["fourier"] = mat(other["fourier"][origin], "pred", c.units)[:, c.jcols]
        if origin in other["lightgbm"]:
            P["lightgbm_blend"] = (mat(other["lightgbm"][origin], "pred", c.units)[:, c.jcols] + lyl) / 2
        o = int(c.weeks.get_loc(origin))
        if o in LV:
            P["baseline_v2"] = LV[o]["forecasts"]["baseline_v2"]
            P["v2_ly"] = LV[o]["forecasts"]["v2_ly"]
        A = ROUTE["assignment"]
        R[origin][f"{EXP4} (emerging)"] = apply_assignment(P, ROUTE["champions"]["emerging"], ty.to_numpy(), A["emerging"])
        if "baseline_v2" in P:
            R[origin][f"{EXP4} (level)"] = apply_assignment(P, ROUTE["champions"]["level"], ty.to_numpy(), A["level"])
        n += 1
    return n


# ---- score: metrics --------------------------------------------------------------------------------------------
def emerging_rows(c, origins, R):
    M, rows = c.M, []
    for o in [int(c.weeks.get_loc(x)) for x in origins]:
        origin = c.weeks[o]
        g, _ = M.truth(o, H)
        if g is None or origin not in R:
            continue
        X, e = c.LH.at(o, MODE)
        preds = {"blend": SL.blend_at(M, X, e, o)}
        preds.update({k: M.predicted_change(o, H, v) for k, v in R[origin].items()})
        km = ~np.isin(M.kdongs, list(c.excluded(o)))
        for name, p in preds.items():
            r = {"origin": origin, "candidate": name, "n_dongs": int(km.sum())}
            for q, tag in ((0.10, "P@10"), (0.05, "P@5"), (0.20, "P@20")):
                tt = topk(g[km], q)
                r[f"{tag}_clean"] = len(topk(p[km], q) & tt) / len(tt)
            r["spearman_clean"] = spearman(p[km], g[km])
            rows.append(r)
    return pd.DataFrame(rows)


def level_rows(c, origins, R, LV):
    M, rows = c.M, []
    for o in [int(c.weeks.get_loc(x)) for x in origins]:
        origin = c.weeks[o]
        if o not in LV:
            raise ValueError(f"{origin.date()}: no baseline_v2 (fewer than 10 earlier origins)")
        d = LV[o]
        t = np.arange(o + 1, o + H + 1)
        Y = M.W[t]
        keep = ~np.isin(c.dongs, list(c.excluded(o)))
        flag = d["past_wape"] >= np.quantile(d["past_wape"][keep], 0.85)
        B = d["forecasts"]["baseline_v2"]
        sel = (~M.mask[t])[:, None] & np.isfinite(B) & keep[None, :]
        cs = dict(d["forecasts"])
        if origin in R:
            cs.update(R[origin])
        ia = int(c.weeks.get_loc(last_known_week(origin)))
        hot_n = int(round(keep.sum() * 0.10))
        Ym = np.where(sel, Y, np.nan)
        ysum = np.nansum(Ym, 0)
        true_hot = set(np.argsort(-np.where(keep, ysum / sel.sum(0).clip(1), -np.inf))[:hot_n])
        persist = M.C[ia - 12:ia + 1].mean(0)
        r = {"origin": origin, "candidate": "persistence (last 13 published weeks)",
             "hot_hit": len(set(np.argsort(-np.where(keep, persist, -np.inf))[:hot_n]) & true_hot) / hot_n}
        rows.append(r)
        for name, P in cs.items():
            Pm = np.where(sel, P, np.nan)
            e13 = np.abs(ysum - np.nansum(Pm, 0)) / ysum
            wk = lambda m: 100 * float(np.nansum(np.abs(Ym - Pm)[m]) / np.nansum(Ym[m]))
            pmean = np.nansum(Pm, 0) / sel.sum(0).clip(1)
            rows.append({"origin": origin, "candidate": name, "n_dongs": int(keep.sum()),
                         "e13_median": float(np.median(e13[keep])), "e13_within_10": float((e13[keep] <= 0.10).mean()),
                         "wape_weekly": wk(sel), "wape_flagged15": wk(sel & flag[None, :]),
                         "e13_median_trusted": float(np.median(e13[keep & ~flag])),
                         "e13_median_flagged": float(np.median(e13[keep & flag])),
                         "hot_hit": len(set(np.argsort(-np.where(keep, pmean, -np.inf))[:hot_n]) & true_hot) / hot_n,
                         "gate_share": d["gate_share"] if "gate" in name else np.nan})
    return pd.DataFrame(rows)


def mbb(d):
    b = CFG["bootstrap"]
    rng = np.random.default_rng(b["seed"])
    n, L = len(d), b["block"]
    k = int(np.ceil(n / L))
    idx = (rng.integers(0, n, size=(b["draws"], k))[:, :, None] + np.arange(L)) % n
    means = d[idx.reshape(b["draws"], -1)[:, :n]].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)), float((means > 0).mean())


def judge(df, cand, champ, col, higher, margin, sp=None, bmin=None):
    """Frozen rule: mean better by >= margin, bootstrap share >= bootstrap_min, 13-week blocks won >= lost,
    (emerging) spearman not lower by more than spearman_tolerance. d > 0 means the challenger is better."""
    p = df.pivot_table(index="origin", columns="candidate", values=[col] + ([sp] if sp else []), dropna=False)
    p = p.loc[p[col][[cand, champ]].notna().all(axis=1)]
    d = (p[col][cand] - p[col][champ]).to_numpy() * (1 if higher else -1)
    lo, hi, share = mbb(d)
    bl = blocks(list(p.index), d)
    r = {"origins": len(d), "mean": [round(float(p[col][cand].mean()), 5), round(float(p[col][champ].mean()), 5)],
         "diff_better": round(float(d.mean()), 5), "ci95_diff_better": [round(lo, 5), round(hi, 5)],
         "origins_better_equal_worse": [int((d > 1e-9).sum()), int((abs(d) <= 1e-9).sum()), int((d < -1e-9).sum())],
         "blocks_won_tied_lost": list(bl), "bootstrap_share": round(share, 3),
         "checks": {"min_diff": bool(d.mean() >= margin) if margin else bool(d.mean() > 0),
                    "bootstrap": bool(share >= (bmin or CFG["bootstrap_min"])), "blocks": bool(bl[0] >= bl[2])}}
    if sp:
        ds = (p[sp][cand] - p[sp][champ]).mean()
        r["spearman_diff"] = None if pd.isna(ds) else round(float(ds), 5)
        r["checks"]["spearman"] = bool(ds >= -CFG["spearman_tolerance"])   # NaN (undefined) fails
    r["bootstrap_min"] = bmin or CFG["bootstrap_min"]
    r["replaces"] = all(r["checks"].values())
    return r


def pick(champ, results):
    """Final model of one area: the champion unless a challenger passes; if several pass, the largest improvement."""
    ok = {name: r for name, r in results.items() if r["replaces"]}
    return max(ok, key=lambda k: ok[k]["diff_better"]) if ok else champ


def score(args):
    check_data_end(args.tag)
    out = out_dir(args.tag)
    out.mkdir(parents=True, exist_ok=True)
    c = Ctx()
    if args.tag == REHEARSAL:
        runs = load_runs(ROOT / f"heat_ml/common/runs/s4_lag_{MODE}")
        em_origins = [c.weeks[o] for o in c.M.origins(H)]
        lo, hi = map(pd.Timestamp, POOL40)
        lv_origins = [w for w in c.weeks if lo <= w <= hi]
        other = {m: load_runs(d) for m, d in SAVED_2025.items()}
    else:
        runs = load_runs(out / "runs")
        other = {m: load_runs(run_dir(args.tag, m)) for m in ("lightgbm", "fourier")}
        origins = test_origins()
        for m, rr in {"ridge": runs, **other}.items():
            missing = [o.date() for o in origins if o not in rr]
            if missing:
                raise SystemExit(f"{m} runs missing for {len(missing)} origins, e.g. {missing[:3]}: run first")
        em_origins = [o for o in origins if c.M.truth(int(c.weeks.get_loc(o)), H)[0] is not None]
        lv_origins = origins
    R = ridge_candidates(c, runs)
    LV = level_candidates(c)
    n_routed = add_routed(c, R, LV, runs, other)
    em = emerging_rows(c, em_origins, R)
    lv = level_rows(c, lv_origins, R, LV)
    em.to_csv(out / "emerging_by_origin.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    lv.to_csv(out / "level_by_origin.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    b2 = CFG["bootstrap_min_two"]
    J = {"emerging": {"ref_adjust": judge(em, "ref_adjust", "ridge v2_final", "P@10_clean", True, CFG["emerging_margin"],
                                          "spearman_clean", b2),
                      f"{EXP4} (emerging)": judge(em, f"{EXP4} (emerging)", "ridge v2_final", "P@10_clean", True,
                                                  CFG["emerging_margin"], "spearman_clean", b2)},
         "level": {"v2_ly+gate": judge(lv, "v2_ly+gate", "baseline_v2", "e13_median", False, CFG["level_min_diff"], bmin=b2),
                   f"{EXP4} (level)": judge(lv, f"{EXP4} (level)", "baseline_v2", "e13_median", False,
                                            CFG["level_min_diff"], bmin=b2)}}
    summ = {
        "tag": args.tag, "routing": {"assignment": CFG["routing"]["assignment"], "variant": ROUTE["variant"],
                                     "origins_with_routed": n_routed}, "config": "config/final_test_2026.yaml", "data_end": str(DATA_END.date()),
        "origins": {"emerging": len(em.origin.unique()), "level": len(lv.origin.unique())},
        "emerging_mean": em.groupby("candidate").mean(numeric_only=True).round(5).to_dict(orient="index"),
        "level_mean": lv.groupby("candidate").mean(numeric_only=True).round(5).to_dict(orient="index"),
        "judgement": {f"{area}: {k} vs {'ridge v2_final' if area == 'emerging' else 'baseline_v2'}": v
                      for area, d in J.items() for k, v in d.items()},
        "reported_not_judged": {
            "emerging: ridge v2_final vs blend": judge(em, "ridge v2_final", "blend", "P@10_clean", True, CFG["emerging_margin"], "spearman_clean"),
            "level: v2_ly vs baseline_v2": judge(lv, "v2_ly", "baseline_v2", "e13_median", False, CFG["level_min_diff"]),
            "level: gate x=0.40 vs baseline_v2": judge(lv, "gate x=0.40", "baseline_v2", "e13_median", False, CFG["level_min_diff"])},
    }
    summ["final_models"] = {"emerging": pick("ridge v2_final", J["emerging"]), "level": pick("baseline_v2", J["level"])}
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["run", "score"])
    ap.add_argument("--tag", required=True, help=f"test2026 or {REHEARSAL}")
    ap.add_argument("--model", choices=["ridge", "lightgbm", "fourier"], default="ridge", help="run step only")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--only")
    args = ap.parse_args()
    (run if args.step == "run" else score)(args)


if __name__ == "__main__":
    main()
