"""ref_adjust (experiments/shift_plan_2026-12-06.md) under the release lag (heat_ml.common.release_lag), 준혁 2026-12-06.

python -m heat_ml.common.score_shift_lag --out reports/shift/release_lag

For each lag mode the saved ridge run (runs/s4_lag_<mode>) is reused: ridge standalone unchanged, only the blend
reference is rebuilt.
  reference  = holiday-aligned same week last year x exp(level_ratio), from the history the lagged model saw:
               fill modes: LagMixin history at the origin (S4 through a(p), gap weeks filled), ratio at the origin;
               shift: S4 through a(p), ratio at a(p) (as ShiftLevelMixin).
  ref_adjust = the same after the step adjustment: change points from heat_ml.level.detect_shifts on the published
               S4 history only (weeks <= a(p)); weeks before a dong's change are multiplied by exp(shift_size).
Check: the rebuilt reference without adjustment must equal the saved seasonal_aligned_level.
Scoring as heat_ml.common.score_lag (34 masked origins / 40 level origins, clear=1 transfer dongs excluded); blend and
baseline_v2 under the same mode are read from reports/release_lag/*_by_origin.csv.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from heat_dl.s4 import Masked, S4Panel, spearman, topk
from heat_ml.festival import counterpart
from heat_ml.level import detect_shifts, level_ratio

from .release_lag import MODES, last_known_week, lag_panel
from .score_rule import COND, H, blocks, load_runs, mat, mbb

ROOT = Path(__file__).resolve().parents[2]
BL, ST = f"{COND}|blend_aligned_level", f"{COND}|standalone"


def reference(hist, end, frame):
    ratio = level_ratio(hist, end).reindex(frame.unit).to_numpy()
    weeks = {w: counterpart(w) for w in frame.week_end.unique()}
    pairs = pd.MultiIndex.from_arrays([frame.week_end.map(weeks), frame.unit])
    return hist.stack(future_stack=True).reindex(pairs).to_numpy() * np.exp(ratio)


def adjust(hist, known, a):
    found = detect_shifts(known, a).dropna(subset=["shift_week"])
    out = hist.copy()
    for unit, row in found.iterrows():
        out.loc[out.index < row.shift_week, unit] *= np.exp(row.shift_size)
    return out, set(found.index)


def forecasts(mode, units):
    panel = lag_panel(mode)
    runs = load_runs(ROOT / f"heat_ml/common/runs/s4_lag_{mode}")
    out, gap = {}, 0.0
    for origin, f in runs.items():
        a = last_known_week(origin)
        known = panel.s4.loc[:a]
        hist, end = (known, a) if mode == "shift" and a < origin else (panel.corrected(origin), origin)
        ref0 = reference(hist, end, f)
        both = np.isfinite(ref0) & np.isfinite(f.seasonal_aligned_level.to_numpy())
        if (np.isfinite(ref0) != np.isfinite(f.seasonal_aligned_level.to_numpy())).any():
            raise ValueError(f"reference coverage differs at {origin.date()} ({mode})")
        if both.any():                                   # shift mode: no reference at the first origins
            gap = max(gap, float(np.max(np.abs(ref0[both] - f.seasonal_aligned_level.to_numpy()[both])
                                        / np.maximum(ref0[both], 1))))
        adj, shifted = adjust(hist, known, a)
        f = f.assign(ref_adj=reference(adj, end, f))
        s = mat(f, ST, units)
        cur = mat(f, BL, units)
        ra = (s + mat(f, "ref_adj", units)) / 2
        out[origin] = ({"ridge v2_final": np.where(np.isfinite(cur), cur, s), "ref_adjust": np.where(np.isfinite(ra), ra, s)},
                       shifted)
    return out, gap


def compare(p, cand, ref, lower_better):
    d = (p[ref] - p[cand] if lower_better else p[cand] - p[ref]).to_numpy()
    lo, hi, share = mbb(d)
    return {"diff": round(float(d.mean()), 4), "better_equal_worse": [int((d > 1e-9).sum()), int((abs(d) <= 1e-9).sum()),
            int((d < -1e-9).sum())], "blocks": blocks(list(p.index), d), "bootstrap_95": [round(lo, 4), round(hi, 4)],
            "bootstrap_share_better": round(share, 3)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    s4 = S4Panel()
    M = Masked(s4)
    units = list(s4.units)
    jcols = [units.index(d) for d in M.dongs]
    old_e = pd.read_csv(ROOT / "reports/release_lag/emerging_by_origin.csv", parse_dates=["origin"])
    old_l = pd.read_csv(ROOT / "reports/release_lag/level_by_origin.csv", parse_dates=["origin"])
    level_origins = sorted(old_l.loc[old_l["mode"].eq("none")].origin.unique())
    em, lv, checks = [], [], {}
    for mode in MODES:
        F, gap = forecasts(mode, units)
        checks[mode] = gap
        for o in M.origins(H):
            origin = M.weeks[o]
            g, _ = M.truth(o, H)
            km = ~np.isin(M.kdongs, list(M.transfer_affected(o, H)))
            tt = topk(g[km])
            preds, shifted = F[origin]
            for k, P in preds.items():
                p = M.predicted_change(o, H, P[:, jcols])
                em.append({"mode": mode, "origin": origin, "candidate": k, "P@10": len(topk(p[km]) & tt) / len(tt),
                           "spearman": spearman(p[km], g[km])})
        for origin in level_origins:
            o = int(M.weeks.get_loc(origin))
            t = np.arange(o + 1, o + H + 1)
            Y = M.W[t]
            notr = ~np.isin(M.dongs, list(M.transfer_affected(o, H)))
            preds, shifted = F[origin]
            sh = notr & np.isin(M.dongs, list(shifted))
            for part, dm in (("all", notr), ("shifted", sh)):
                sel = (~M.mask[t])[:, None] & dm[None, :]
                for k, P in preds.items():
                    P = P[:, jcols]
                    lv.append({"mode": mode, "part": part, "origin": origin, "candidate": k,
                               "abs_err": float(np.abs(Y - P)[sel].sum()), "actual": float(Y[sel].sum())})
    em, lv = pd.DataFrame(em), pd.DataFrame(lv)
    lv["wape"] = 100 * lv.abs_err / lv.actual
    em.to_csv(args.out / "emerging_by_origin.csv", index=False, encoding="utf-8-sig")
    lv.to_csv(args.out / "level_by_origin.csv", index=False, encoding="utf-8-sig")

    summary = {"check_reference_rebuild_max_rel_gap": checks}
    for mode in MODES:
        e = pd.concat([em.loc[em["mode"].eq(mode)],
                       old_e.loc[old_e["mode"].eq(mode) & old_e.candidate.eq("blend")]])
        old_ridge = old_e.loc[old_e["mode"].eq(mode) & old_e.candidate.eq("ridge v2_final")].set_index("origin")["P@10"]
        pe = e.pivot(index="origin", columns="candidate", values="P@10")
        ps = e.pivot(index="origin", columns="candidate", values="spearman")
        la = lv.loc[lv["mode"].eq(mode) & lv.part.eq("all")]
        pl = pd.concat([la, old_l.loc[old_l["mode"].eq(mode) & old_l.candidate.eq("baseline_v2")]]).pivot(
            index="origin", columns="candidate", values="wape")
        old_lr = old_l.loc[old_l["mode"].eq(mode) & old_l.candidate.eq("ridge v2_final")].set_index("origin").wape
        sh = lv.loc[lv["mode"].eq(mode) & lv.part.eq("shifted")]
        summary[mode] = {
            "check_ridge_matches_release_lag_report": [float((pe["ridge v2_final"] - old_ridge).abs().max()),
                                                       float((pl["ridge v2_final"] - old_lr).abs().max())],
            "P@10": pe.mean().round(4).to_dict(), "spearman": ps.mean().round(4).to_dict(),
            "mean_wape": pl.mean().round(3).to_dict(),
            "shifted_pooled_wape": sh.groupby("candidate").apply(lambda x: 100 * x.abs_err.sum() / x.actual.sum(),
                                                                 include_groups=False).round(3).to_dict(),
            "ref_adjust_vs_ridge": {"P@10": compare(pe, "ref_adjust", "ridge v2_final", False),
                                    "spearman": compare(ps, "ref_adjust", "ridge v2_final", False),
                                    "wape": compare(pl, "ref_adjust", "ridge v2_final", True)},
            "ref_adjust_vs_blend_P@10": compare(pe, "ref_adjust", "blend", False),
            "ref_adjust_vs_baseline_v2_wape": compare(pl, "ref_adjust", "baseline_v2", True)}
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str),
                                           encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
