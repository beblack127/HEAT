"""Score heat_dl.run_common forecasts under the team common setting.

python -m heat_dl.score_common --runs heat_dl/runs/s4_masked
Level (WAPE, %): 416 team-common dongs, truth = raw y, target weeks touching an anomaly window are dropped
  (재민 ANOMALIES, Sunday keys). Origins = 재민's masked origins for that horizon (13: 34, 8: 44, 4: 43).
  WAPE per origin = 100 × Σ|y − ŷ| / Σ y over scored dong-weeks; tables average the origins.
Emerging (P@10, Spearman): 재민's truth() exactly (heat_dl.s4.Masked), size-floor dongs (318), baselines
  momentum / change_4w / blend from the S4 input. Model predictions: log share of the forecasts on the same
  masked weeks − log share of the same weeks a year earlier.
'notransfer': dongs with a clear aggregation transfer in weeks o−64 .. o+h are dropped at that origin
  (재민 panel.transfer_affected), for both level and emerging.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from heat_ml.data import HORIZON, WEEK

from .s4 import Masked, S4Panel, common_416, spearman, topk

LAG = 52


def load_forecasts(runs):
    """{(variant, model): DataFrame origin, unit, week_end, h, seed*}"""
    out = {}
    for path in sorted((runs / "forecasts").glob("*.csv.gz")):
        if ".tmp." in path.name:
            continue
        v, m, _ = path.name.split("_", 2)
        out.setdefault((v, m), []).append(pd.read_csv(path, dtype={"unit": str}, parse_dates=["origin", "week_end"]))
    return {k: pd.concat(v, ignore_index=True) for k, v in out.items()}


def default_and_seasonal(panel, origin):
    """1:1 default (exp of the DL base: sqrt(prior-year week × recent 13-week mean)) and seasonal naive,
    both from the S4 history as of the origin (same rules as heat_dl.windows / models.base_of)."""
    hist = panel.corrected(origin)
    Y = hist.reindex(panel.weeks).to_numpy(dtype="float64")
    i = int(panel.weeks.get_loc(origin))
    scale = np.nanmean(Y[i - 12:i + 1], axis=0)
    t = np.arange(i + 1, i + 1 + HORIZON)
    anchor = Y[t - LAG]
    ok = np.isfinite(anchor) & (anchor > 0)
    default = np.where(ok, np.sqrt(np.where(ok, anchor, 1.0) * scale), scale)
    naive = np.repeat(Y[i][None, :], HORIZON, axis=0)
    return default, anchor, naive                                    # 13 × units


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, required=True)
    args = ap.parse_args()
    out = args.runs / "scores"
    out.mkdir(parents=True, exist_ok=True)

    panel = S4Panel()
    M = Masked(panel)
    units = list(panel.units)
    uix = {u: k for k, u in enumerate(units)}
    jcols = [uix[d] for d in M.dongs]                  # 재민's 424-dong order
    common = common_416()
    cmask = np.isin(units, common)
    fc = load_forecasts(args.runs)
    ml = {}
    for path in sorted((args.runs / "ml_ref").glob("ridge_*.csv.gz")):
        f = pd.read_csv(path, dtype={"unit": str}, parse_dates=["origin", "week_end"])
        ml[f.origin.iloc[0]] = f
    MLCOLS = {"ref|ridge(준혁 v2_final, blend_aligned_level)": [c for c in (ml and next(iter(ml.values())).columns)
                                                                   if str(c).endswith("|blend_aligned_level")],
              "ref|ridge(준혁, standalone)": [c for c in (ml and next(iter(ml.values())).columns)
                                              if str(c).endswith("|standalone")]}
    raw = panel.raw.reindex(panel.weeks).to_numpy(dtype="float64")

    def matrices(o_idx):
        """All candidate forecasts at origin index o_idx as {name: 13 × units}; per-seed DL as name|seedN."""
        origin = M.weeks[o_idx]
        d, s, nv = default_and_seasonal(panel, origin)
        mats = {"1:1 default(학습 없음)": d, "seasonal(작년 같은 주)": s, "naive(지난주)": nv}
        for (v, m), frame in fc.items():
            part = frame.loc[frame.origin.eq(origin)]
            if part.empty:
                continue
            seeds = [c for c in part.columns if c.startswith("seed")]
            piv = {c: part.pivot(index="h", columns="unit", values=c).reindex(columns=units).to_numpy() for c in seeds}
            mats[f"dl|{v}|{m}"] = np.mean([piv[c] for c in seeds], axis=0)
            for c in seeds:
                mats[f"dl|{v}|{m}|{c}"] = piv[c]
        if origin in ml:
            f = ml[origin]
            for name, cols in MLCOLS.items():
                if cols:
                    mats[name] = f.pivot(index="h", columns="unit", values=cols[0]).reindex(columns=units).to_numpy()
        return mats

    level_rows, em_rows, cache = [], [], {}
    for h in (13, 8, 4):
        for o in M.origins(h):
            if o not in cache:
                cache[o] = matrices(o)
            mats = cache[o]
            origin = M.weeks[o]
            t = np.arange(o + 1, o + 1 + h)
            Y = raw[t]
            wmask = ~M.mask[t]
            affected = M.transfer_affected(o, h)
            not_tr = ~np.isin(units, list(affected))
            for name, P in mats.items():
                P = P[:h]
                for scope, weeks_ok in (("masked", wmask), ("all_weeks", np.ones(h, bool))):
                    for tr, dmask in (("with_transfer", cmask), ("notransfer", cmask & not_tr)):
                        sel = weeks_ok[:, None] & dmask[None, :] & np.isfinite(Y) & np.isfinite(P)
                        level_rows.append({"h": h, "origin": str(origin.date()), "candidate": name, "scope": scope,
                                           "transfer": tr, "dong_weeks": int(sel.sum()),
                                           "wape": 100 * np.abs(Y - P)[sel].sum() / Y[sel].sum()})
            if h == 13:                          # horizon buckets inside the 13-week forecast (masked, with transfer dongs)
                for lo, hi in ((1, 4), (5, 8), (9, 13)):
                    for name, P in mats.items():
                        sel = (wmask[:, None] & cmask[None, :] & np.isfinite(Y) & np.isfinite(P))
                        sel[:lo - 1] = False
                        sel[hi:] = False
                        level_rows.append({"h": f"{lo}-{hi}", "origin": str(origin.date()), "candidate": name,
                                           "scope": "masked", "transfer": "with_transfer", "dong_weeks": int(sel.sum()),
                                           "wape": 100 * np.abs(Y - P)[sel].sum() / Y[sel].sum() if sel.any() else np.nan})
            # emerging
            g, nS = M.truth(o, h)
            preds = dict(M.baselines(o, h))
            for name, P in mats.items():
                if name.startswith("seasonal") or name.startswith("naive"):
                    continue                     # seasonal: constant zero change; naive: not a 13-week share model
                preds[name] = M.predicted_change(o, h, P[:, jcols])
            keep_tr = ~np.isin(M.kdongs, list(affected))
            for tr, km in (("with_transfer", np.ones(len(g), bool)), ("notransfer", keep_tr)):
                gg = g[km]
                tt = topk(gg)
                for name, p in preds.items():
                    pp = p[km]
                    em_rows.append({"h": h, "origin": str(origin.date()), "candidate": name, "transfer": tr,
                                    "scored_weeks": nS, "dongs": int(km.sum()),
                                    "P@10": len(topk(pp) & tt) / len(tt), "spearman": spearman(pp, gg),
                                    "top10_in_top20": len(topk(pp, 0.2) & tt) / len(tt)})
    lv, em = pd.DataFrame(level_rows), pd.DataFrame(em_rows)
    lv.to_csv(out / "level_by_origin.csv", index=False, encoding="utf-8-sig")
    em.to_csv(out / "emerging_by_origin.csv", index=False, encoding="utf-8-sig")
    print("level rows", len(lv), "emerging rows", len(em))


if __name__ == "__main__":
    main()
