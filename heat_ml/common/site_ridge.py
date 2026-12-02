"""준혁 ridge (v2_final) emerging values for the dong page (data/processed/site, schema SCHEMA.md).

python -m heat_ml.common.site_ridge --origin 2025-05-26      # Monday key of the page's origin week
python -m heat_ml.common.site_ridge --origin 2025-08-25

Why only emerging: under config/selection_rule.yaml the ridge passes all five emerging checks against blend, but does
not beat baseline_v2 on level (reports/ml_common/REPORT_2026-11-30.md). So the level forecast and 80% range stay
baseline_v2 (재민 src/site_prep/make_dong_json.py) and only the emerging values come from here.

Writes data/processed/site/models/junhyeok_ridge_<origin>.json (always). If the page files (dongs.json, index.json,
sample_*.json) are for the same origin week, the values are also added there under `models.junhyeok_ridge`.

1. Forecast: ridge|base_lag0_aligned+holiday+festival_sens+semester+semester_amp, blend_aligned_level, S4 input,
   data through 2025-08-31 only. A backtest origin reuses heat_ml/common/runs/s4/ridge_<sunday>.csv.gz (same model,
   fit on data up to the origin); the last data week is forecast here (heat_ml/common/runs/s4_site).
2. Score: log Seoul share of the forecast - log Seoul share of the same weeks a year earlier (S4 input, which equals
   raw outside the anomaly windows). Shares use 재민's 424 dongs (heat_dl.s4.Masked) as the denominator; the two units
   his 424 leave out (용신동 11230536, 개포3동 11680675: codes changed in his daily data) are added on that same
   scale, so the page's 426 units can all be ranked and the 424 dongs' values do not move.
   - Origin with a masked truth (a backtest origin): the weeks scored by 재민 truth() only, so the score, rank and
     the actual result are on the same weeks (weeks whose year-earlier week is in an anomaly window are left out).
   - Last data week (2025-08-25): all 13 weeks; most year-earlier weeks are in the 2024-08~10 window (S4 values).
3. Ranked dongs: the page's ranked dongs when the page is for this origin; otherwise the size floor (318 of the 424,
   plus an added unit above the same floor: 용신동) minus the dongs with a clear count transfer in weeks o-64 .. o+13
   (재민 transfer_affected), as the page does.
4. Probability by rank group (1-10, 11-20, 21-32, 33-48, 49-80, 81+): share of dongs in the true top 10% among
   dongs at that ridge rank, over the masked origins whose 13 weeks ended by this origin (walk-forward), transfer
   dongs not ranked. band: high = 1-10, middle = 11-48, low = 49+ (same as blend).
5. parts: why the dong ranks where it does (heat_ml.common.ridge_parts). The ridge is refit at the origin with the
   saved alpha (it must reproduce the saved forecast); each feature group's movement against the same point a year
   earlier, weighted over the scored weeks and taken against the 424-dong average, is one driver (half weight, as the
   score blends 1:1), the aligned-last-year half is one more, and base_effect (last year's weeks against what the
   model expected a year earlier) another. drivers = up to 3 largest (>= 0.01); residual = the rest.
   ridge_half / last_year_aligned_half are kept from the first version.
6. actual (backtest origin only): the masked truth for these weeks: share change, rank, and whether it was in the
   true top 10%. It is the result the page can show next to the forecast.
"""

import argparse
import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from heat_dl.s4 import LAG, Masked, S4Panel, spearman, topk
from heat_ml.models import forecast

from .ridge_parts import BASE, GROUPS as PART_GROUPS, LY_HALF, drivers, ridge_parts
from .run_ridge import CONDITION, build_panel
from .score_rule import load_runs, mat

ROOT = Path(__file__).resolve().parents[2]
H = 13
EDGES, GROUPS = [10, 20, 32, 48, 80, 10 ** 6], ["1-10", "11-20", "21-32", "33-48", "49-80", "81+"]
BAND = lambda k: "high" if k == 0 else ("middle" if k <= 3 else "low")
NAME = f"ridge|{CONDITION}"
BLEND = "blend(4주 변화+0.25×기저 단계)"


def ranks(v):
    r = np.empty(len(v), int)
    r[np.argsort(-v, kind="stable")] = np.arange(1, len(v) + 1)
    return r


def ridge_frame(sunday, last_week):
    """Ridge forecasts at the origin: the backtest file when there is one, else fit and forecast now."""
    path = ROOT / f"heat_ml/common/runs/s4/ridge_{sunday.date()}.csv.gz"
    if not path.is_file():
        if not last_week:
            raise FileNotFoundError(f"No backtest ridge run at {sunday.date()}: run heat_ml.common.run_ridge first.")
        out = ROOT / "heat_ml/common/runs/s4_site"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"ridge_{sunday.date()}.csv.gz"
        if not path.is_file():
            panel = build_panel("s4")
            frame = panel.examples([sunday])
            wide = frame[["origin", "unit", "week_end", "h", "seasonal", "seasonal_aligned_level"]].copy()
            pred, audit = forecast(panel, sunday, "ridge", CONDITION, 1, staged=True)
            wide[f"{NAME}|standalone"] = pred
            wide[f"{NAME}|blend_aligned_level"] = (pred + wide.seasonal_aligned_level.to_numpy()) / 2
            wide.to_csv(path, index=False, compression="gzip")
            (out / f"ridge_{sunday.date()}.json").write_text(json.dumps(
                {"params": audit["params"], "training_rows": audit["training_rows"]}, default=str))
    f = pd.read_csv(path, dtype={"unit": str}, parse_dates=["origin", "week_end"])
    f[f"{NAME}|aligned_last_year"] = f.seasonal_aligned_level
    return f, str(path.relative_to(ROOT)).replace("\\", "/")


def calibrate(M, units, jcols, o):
    """Hit rate of the true top 10% by ridge rank group over the masked origins whose 13 weeks ended by o."""
    ml = load_runs(ROOT / "heat_ml/common/runs/s4")
    used = [p for p in M.origins(H) if p + H <= o]
    hits = {k: [] for k in range(6)}
    for p in used:
        g, _ = M.truth(p, H)
        pr = M.predicted_change(p, H, mat(ml[M.weeks[p]], f"{NAME}|blend_aligned_level", units)[:, jcols])
        m = ~np.isin(M.kdongs, list(M.transfer_affected(p, H)))
        g, pr = g[m], pr[m]
        hit = np.isin(np.arange(len(g)), list(topk(g)))
        grp = np.searchsorted(EDGES, ranks(pr))
        for k in range(6):
            hits[k].append(hit[grp == k])
    return [float(np.concatenate(hits[k]).mean()) for k in range(6)], used


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--origin", default="2025-08-25", help="Monday of the page's origin week")
    ap.add_argument("--site", type=Path, default=ROOT / "data/processed/site")
    args = ap.parse_args()
    monday = pd.Timestamp(args.origin)
    if monday.weekday() != 0:
        raise ValueError("--origin is the Monday key of the origin week (재민's page convention).")
    sunday = monday + timedelta(days=6)

    s4 = S4Panel()
    M = Masked(s4)
    units = list(s4.units)
    jcols = [units.index(d) for d in M.dongs]
    o = int(M.weeks.get_loc(sunday))
    last_week = o == M.i_end
    g_true, n_scored = (None, 0) if last_week else M.truth(o, H)
    if not last_week and g_true is None:
        raise ValueError(f"{monday.date()} has too few clean weeks to score (재민 truth()); pick a masked origin.")
    weeks = list(range(o + 1, o + H + 1)) if last_week else M.scored_weeks(o, H)

    f, source = ridge_frame(sunday, last_week)
    # 재민's 424 dongs leave out 용신동 and 개포3동 (codes changed in his daily data), but the page joins them (426
    # units). They go after the 424 as extra columns; every share keeps the 424-dong total as its denominator, so the
    # 424 dongs' values are exactly as before and an extra unit's share is on the same scale.
    extra = [u for u in units if u not in M.dongs]
    pool, nb = list(M.dongs) + extra, len(M.dongs)
    pcols = [units.index(d) for d in pool]
    C_ext = s4.s4.loc[M.weeks, pool].to_numpy(dtype="float64")     # S4 input
    W_ext = s4.raw.loc[M.weeks, pool].to_numpy(dtype="float64")    # raw (truth)

    def lsh(X, rows):
        v = X[rows].sum(0)
        return np.log(v / v[:nb].sum())

    ly_share = lsh(C_ext, [t - LAG for t in weeks])            # S4 (= raw outside anomaly windows)

    def change(col):
        P = mat(f, f"{NAME}|{col}", units)[:, pcols][[t - o - 1 for t in weeks]]
        v = P.sum(0)
        return np.log(v / v[:nb].sum()) - ly_share

    score = change("blend_aligned_level")
    part_ridge, part_ly = change("standalone"), change("aligned_last_year")
    alpha = json.loads((ROOT / source).with_suffix("").with_suffix(".json").read_text())["params"]["alpha"]
    groups, parts_check = ridge_parts(build_panel("s4"), sunday, CONDITION, alpha, units, pool,
                                      [t - o - 1 for t in weeks], mat(f, f"{NAME}|standalone", units), n_base=nb)
    rate, used = calibrate(M, units, jcols, o)

    # ranked dongs, and the blend rank to compare with
    pos = {d: i for i, d in enumerate(pool)}
    page_dj = json.loads((args.site / "dongs.json").read_text(encoding="utf-8"))
    page_match = page_dj["meta"].get("origin_week") == str(monday.date())
    if page_match:
        ranked = [c for c, v in page_dj["dongs"].items() if v["emerging"] is not None]
        blend_rank = {c: page_dj["dongs"][c]["emerging"]["rank"] for c in ranked}
    else:
        excl = M.transfer_affected(o, H)
        y23 = W_ext[[i for i, w in enumerate(M.weeks) if w.year == 2023]].mean(0)
        floor = np.quantile(y23[:nb], 0.25)                        # 재민's size floor on the 424
        sized = [*M.kdongs, *(u for u in extra if y23[pos[u]] >= floor)]
        ranked = [c for c in sized if c not in excl]
    missing = [c for c in ranked if c not in pos]
    ranked = [c for c in ranked if c in pos]
    rk = dict(zip(ranked, ranks(np.array([score[pos[c]] for c in ranked]))))

    # blend (재민 feats) on the same 424-denominator shares, so the extra units have one too
    r = lambda a, b: list(range(a, b + 1))
    yo4 = lsh(C_ext, r(o - 3, o)) - lsh(C_ext, r(o - 3 - LAG, o - LAG))
    blend_all = yo4 + 0.25 * (lsh(C_ext, r(o - 3 - LAG, o - LAG)) - lsh(C_ext, r(o + 1 - LAG, o + H - LAG)))
    kidx = [pos[c] for c in M.kdongs]
    if not np.allclose(blend_all[kidx], M.baselines(o, H)[BLEND]):
        raise ValueError("Blend on the extended shares does not match 재민 baselines() on the 424.")
    if not page_match:
        blend_rank = dict(zip(ranked, ranks(np.array([blend_all[pos[c]] for c in ranked]))))

    actual, summary = {}, None
    if g_true is not None:
        g_pool = lsh(W_ext, M.scored_weeks(o, H)) - lsh(W_ext, [t - LAG for t in M.scored_weeks(o, H)])
        if not np.allclose(g_pool[kidx], g_true):
            raise ValueError("Truth on the extended shares does not match 재민 truth() on the 424.")
        gk = np.array([g_pool[pos[c]] for c in ranked])
        ark = dict(zip(ranked, ranks(gk)))
        top_true = {ranked[i] for i in topk(gk)}
        k10 = len(top_true)
        top_ridge = {c for c in ranked if rk[c] <= k10}
        top_blend = {c for c in ranked if blend_rank[c] <= k10}
        actual = {c: {"share_change": round(float(gk[i]), 4), "rank": int(ark[c]), "in_true_top10pct": c in top_true}
                  for i, c in enumerate(ranked)}
        summary = {"dongs": len(ranked), "top10pct": k10, "scored_weeks": n_scored,
                   "ridge": {"P@10": round(len(top_ridge & top_true) / k10, 3),
                             "spearman": round(spearman(np.array([score[pos[c]] for c in ranked]), gk), 3)},
                   "blend": {"P@10": round(len(top_blend & top_true) / k10, 3),
                             "spearman": round(spearman(np.array([blend_all[pos[c]] for c in ranked]), gk), 3)}}

    by_dong = {}
    for c in ranked:
        i = pos[c]
        by = {k: float(groups.loc[c, k] / 2) for k in PART_GROUPS}
        by[LY_HALF[0]] = float(part_ly[i] / 2)
        by[BASE[0]] = float((groups.loc[c, BASE[0]] - ly_share[i]) / 2)
        by_dong[c] = by
    # the part every ranked dong shares (shares are not centred); it moves no rank
    common = float(np.median([score[pos[c]] - sum(by_dong[c].values()) for c in ranked]))

    meta = {
        "label": "준혁 ML (ridge v2_final)",
        "use": "emerging only; level forecast and range stay baseline_v2 (config/selection_rule.yaml)",
        "model": f"{NAME}, blend_aligned_level = (ridge + holiday/level-aligned same week last year) / 2, S4 input, "
                 "alpha tuned on the two 13-week blocks before the origin",
        "origin_week": str(monday.date()), "origin_sunday": str(sunday.date()),
        "forecast_weeks": [str((monday + timedelta(weeks=s)).date()) for s in range(1, H + 1)],
        "scored_weeks": [str((monday + timedelta(weeks=t - o)).date()) for t in weeks],
        "scored_weeks_note": ("weeks whose year-earlier week is in an anomaly window are left out, as in the masked truth"
                              if not last_week else "all 13 weeks; most year-earlier weeks are S4-corrected anomaly weeks"),
        "emerging_score": "log Seoul share of the scored forecast weeks - log share of the same weeks a year earlier",
        "emerging_probability_by_rank_13w": dict(zip(GROUPS, [round(x, 3) for x in rate])),
        "probability_from": f"{len(used)} masked 13-week origins that ended by this origin "
                            f"({(M.weeks[used[0]] - timedelta(days=6)).date()} .. {(M.weeks[used[-1]] - timedelta(days=6)).date()} Monday keys), "
                            "transfer dongs not ranked",
        "ranked_dongs": "page's ranked dongs" if page_match else "size floor minus count-transfer dongs (재민 transfer_affected)",
        "unranked_codes_not_in_424": missing,
        "units_added_to_424": [c for c in extra if c in rk],
        "units_added_note": "재민's 424 leave these out (codes changed in his daily data); the page joins them. Their "
                            "shares use the 424-dong total as denominator, so the 424 dongs' scores are unchanged. "
                            "S4 used the Seoul factor for them in the anomaly windows; probability by rank group "
                            "still counts on the 424 backtest",
        "forecast_file": source,
        "parts_method": "heat_ml/common/ridge_parts.py: ridge refit at the origin (alpha %s, max rel diff to the saved "
                        "forecast %.1e); per feature group, movement against the same point a year earlier, weighted "
                        "over the scored weeks, against the 424-dong average, half weight (1:1 blend); base_effect = log share of the "
                        "year-ago ridge forecast - log share of the year-ago actual, half weight. "
                        "drivers = up to 3 largest by size, at least 0.01; parts_common = the part all ranked dongs share (median of "
                        "score - sum of by_group; it moves no rank); residual = score - sum of by_group - parts_common; "
                        "residual_large = the residual is at least as large as every group (the reasons do not explain the score)" % (alpha, parts_check["refit_max_rel_diff"]),
        "parts_common": round(common, 4),
        "parts_groups": {**{k: {"label": v[0], "features": list(v[1])} for k, v in PART_GROUPS.items()},
                         LY_HALF[0]: {"label": LY_HALF[1], "features": ["seasonal_aligned_level (blend half)"]},
                         BASE[0]: {"label": BASE[1], "features": ["year-ago ridge forecast vs year-ago actual (log share)"]}},
        "actual_at_this_origin": summary,
        "selection_check": "reports/ml_common/REPORT_2026-11-30.md: S4 P@10 0.631 vs blend 0.589, bootstrap 0.98, all 5 checks pass",
        "status": "candidate representative emerging model; the team has not confirmed it yet",
    }
    def parts_record(c, i):
        by = by_dong[c]
        rest = float(score[i] - sum(by.values()) - common)
        return {"ridge_half": round(float(part_ridge[i] / 2), 4),
                "last_year_aligned_half": round(float(part_ly[i] / 2), 4),
                "drivers": drivers(by), "by_group": {k: round(v, 4) for k, v in by.items()},
                "residual": round(rest, 4), "residual_large": bool(abs(rest) >= max(abs(v) for v in by.values()))}

    records = {}
    for c in ranked:
        i, k = pos[c], int(np.searchsorted(EDGES, rk[c]))
        records[c] = {"horizon_weeks": H, "score": round(float(score[i]), 4), "rank": int(rk[c]), "of": len(ranked),
                      "rank_group": GROUPS[k], "probability": round(rate[k], 3), "band": BAND(k),
                      "rank_change_vs_blend": int(blend_rank[c] - rk[c]),
                      "parts": parts_record(c, i)}
        if actual:
            records[c]["actual"] = actual[c]

    out = args.site / "models" / f"junhyeok_ridge_{monday.date()}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"meta": meta, "dongs": records}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    if page_match:                                             # also add to the page files
        ix = json.loads((args.site / "index.json").read_text(encoding="utf-8"))
        page_dj["meta"].setdefault("models", {})["junhyeok_ridge"] = meta
        ix["meta"].setdefault("models", {})["junhyeok_ridge"] = meta
        for c, v in page_dj["dongs"].items():
            v.setdefault("models", {})["junhyeok_ridge"] = {"emerging": records.get(c)}
        for row in ix["dongs"]:
            em = records.get(row["code"])
            row.setdefault("models", {})["junhyeok_ridge"] = {"emerging_band": em["band"] if em else None,
                                                              "emerging_probability": em["probability"] if em else None,
                                                              "emerging_rank": em["rank"] if em else None}
        sep = (",", ":")
        (args.site / "dongs.json").write_text(json.dumps(page_dj, ensure_ascii=False, separators=sep), encoding="utf-8")
        (args.site / "index.json").write_text(json.dumps(ix, ensure_ascii=False, separators=sep), encoding="utf-8")
        for sample in sorted(args.site.glob("sample_*.json")):
            s = json.loads(sample.read_text(encoding="utf-8"))
            s["meta"] = page_dj["meta"]
            s["dong"].setdefault("models", {})["junhyeok_ridge"] = page_dj["dongs"][s["dong"]["code"]]["models"]["junhyeok_ridge"]
            sample.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")

    print("origin", monday.date(), "page match", page_match, "ranked", len(ranked), "missing", missing,
          "scored weeks", len(weeks), "calibration origins", len(used))
    print("rates", [round(x, 3) for x in rate], "actual", summary)
    for c in sorted(rk, key=rk.get)[:10]:
        a = f" actual {actual[c]['rank']}" if actual else ""
        print(rk[c], c, "blend", blend_rank[c], a)


if __name__ == "__main__":
    main()
