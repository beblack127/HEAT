"""Add 준혁 ridge (v2_final) emerging values to the dong page JSON (data/processed/site, schema SCHEMA.md).

python -m heat_ml.common.site_ridge [--site data/processed/site]

Why only emerging: under config/selection_rule.yaml the ridge passes all five emerging checks against blend, but does
not beat baseline_v2 on level (reports/ml_common/REPORT_2026-11-30.md). So `forecast` (level, 80% range) stays
baseline_v2 and only the emerging values are added, under `models.junhyeok_ridge` as SCHEMA.md proposes.

1. Forecast: ridge|base_lag0_aligned+holiday+festival_sens+semester+semester_amp, blend_aligned_level, S4 input,
   origin 2025-08-31 (Sunday of 재민's origin week 2025-08-25), weeks 2025-09-07 .. 2025-11-30 (Monday keys
   2025-09-01 .. 2025-11-24, the same 13 weeks as the page). Data through 2025-08-31 only.
2. Score: log Seoul share of the forecast over the 13 weeks - log Seoul share of the same weeks a year earlier
   (t - 52, S4-corrected, because 2024-09..10 is inside the 2024-08~10 anomaly window). Shares over 재민's 424
   dongs (heat_dl.s4.Masked), as in the backtest.
3. Ranked dongs: exactly the dongs 재민's page ranks (emerging != null: size floor, no count transfer).
4. Probability by rank group (1-10, 11-20, 21-32, 33-48, 49-80, 81+): share of dongs in the true top 10% among
   dongs at that ridge rank, over the 34 masked 13-week origins (heat_ml/common/runs/s4), transfer dongs not ranked,
   as make_dong_json.py does for blend. band: high = 1-10, middle = 11-48, low = 49+ (same as blend).
5. parts: the predicted share change split into the ridge half and the aligned last-year half (v2_final is their mean).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from heat_dl.s4 import LAG, Masked, S4Panel, topk
from heat_ml.models import forecast

from .run_ridge import CONDITION, build_panel
from .score_rule import load_runs, mat

ROOT = Path(__file__).resolve().parents[2]
ORIGIN = pd.Timestamp("2025-08-31")
H = 13
EDGES, GROUPS = [10, 20, 32, 48, 80, 10 ** 6], ["1-10", "11-20", "21-32", "33-48", "49-80", "81+"]
BAND = lambda k: "high" if k == 0 else ("middle" if k <= 3 else "low")
NAME = f"ridge|{CONDITION}"


def ranks(v):
    r = np.empty(len(v), int)
    r[np.argsort(-v, kind="stable")] = np.arange(1, len(v) + 1)
    return r


def calibrate(M, units, jcols):
    """Hit rate of the true top 10% by ridge rank group over the 34 masked origins (transfer dongs not ranked)."""
    ml = load_runs(ROOT / "heat_ml/common/runs/s4")
    hits = {k: [] for k in range(6)}
    for o in M.origins(H):
        g, _ = M.truth(o, H)
        p = M.predicted_change(o, H, mat(ml[M.weeks[o]], f"{NAME}|blend_aligned_level", units)[:, jcols])
        m = ~np.isin(M.kdongs, list(M.transfer_affected(o, H)))
        g, p = g[m], p[m]
        hit = np.isin(np.arange(len(g)), list(topk(g)))
        grp = np.searchsorted(EDGES, ranks(p))
        for k in range(6):
            hits[k].append(hit[grp == k])
    return [float(np.concatenate(hits[k]).mean()) for k in range(6)], len(M.origins(H))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--site", type=Path, default=ROOT / "data/processed/site")
    args = ap.parse_args()

    # 1. forecast at the page origin
    out = ROOT / "heat_ml/common/runs/s4_site"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"ridge_{ORIGIN.date()}.csv.gz"
    if not path.is_file():
        panel = build_panel("s4")
        frame = panel.examples([ORIGIN])
        wide = frame[["origin", "unit", "week_end", "h", "seasonal", "seasonal_aligned_level"]].copy()
        pred, audit = forecast(panel, ORIGIN, "ridge", CONDITION, 1, staged=True)
        wide[f"{NAME}|standalone"] = pred
        wide[f"{NAME}|aligned_last_year"] = wide.seasonal_aligned_level.to_numpy()
        wide[f"{NAME}|blend_aligned_level"] = (pred + wide.seasonal_aligned_level.to_numpy()) / 2
        wide.to_csv(path, index=False, compression="gzip")
        (out / f"ridge_{ORIGIN.date()}.json").write_text(json.dumps(
            {"params": audit["params"], "training_rows": audit["training_rows"]}, default=str))
    f = pd.read_csv(path, dtype={"unit": str}, parse_dates=["origin", "week_end"])

    s4 = S4Panel()
    M = Masked(s4)
    units = list(s4.units)
    jcols = [units.index(d) for d in M.dongs]
    o = int(M.weeks.get_loc(ORIGIN))
    if o != M.i_end:
        raise ValueError("The page origin must be the last data week.")
    ly = [t - LAG for t in range(o + 1, o + H + 1)]
    ly_share = M.lsh(M.C, ly)                                   # 424 dongs, S4

    def change(col):
        P = mat(f, f"{NAME}|{col}", units)[:, jcols]
        s = P.sum(0)
        return np.log(s / s.sum()) - ly_share

    score = change("blend_aligned_level")
    part_ridge, part_ly = change("standalone"), change("aligned_last_year")
    rate, n_origins = calibrate(M, units, jcols)

    # 3. rank exactly the dongs the page ranks
    dj = json.loads((args.site / "dongs.json").read_text(encoding="utf-8"))
    ix = json.loads((args.site / "index.json").read_text(encoding="utf-8"))
    pos = {d: i for i, d in enumerate(M.dongs)}
    ranked = [c for c, v in dj["dongs"].items() if v["emerging"] is not None]
    missing = [c for c in ranked if c not in pos]
    ranked = [c for c in ranked if c in pos]
    sc = np.array([score[pos[c]] for c in ranked])
    rk = dict(zip(ranked, ranks(sc)))

    model_meta = {
        "label": "준혁 ML (ridge v2_final)",
        "use": "emerging only; level forecast and range stay baseline_v2 (config/selection_rule.yaml)",
        "model": f"{NAME}, blend_aligned_level = (ridge + holiday/level-aligned same week last year) / 2, S4 input, "
                 "alpha tuned on the two 13-week blocks before the origin",
        "forecast_origin_sunday": str(ORIGIN.date()),
        "emerging_score": "log Seoul share of the 13 forecast weeks - log share of the same weeks a year earlier (S4)",
        "emerging_probability_by_rank_13w": dict(zip(GROUPS, [round(x, 3) for x in rate])),
        "probability_from": f"{n_origins} masked 13-week origins (2024-03-25 .. 2025-05-26 Monday keys), transfer dongs not ranked",
        "selection_check": "reports/ml_common/REPORT_2026-11-30.md: S4 P@10 0.631 vs blend 0.589, bootstrap 0.98, all 5 checks pass",
        "unranked_codes_not_in_424": missing,
        "status": "candidate representative emerging model; the team has not confirmed it yet",
    }
    dj["meta"].setdefault("models", {})["junhyeok_ridge"] = model_meta
    ix["meta"].setdefault("models", {})["junhyeok_ridge"] = model_meta
    for c, v in dj["dongs"].items():
        em = None
        if c in rk:
            i, k = pos[c], int(np.searchsorted(EDGES, rk[c]))
            base = v["emerging"]
            em = {"horizon_weeks": H, "score": round(float(score[i]), 4), "rank": int(rk[c]), "of": len(ranked),
                  "rank_group": GROUPS[k], "probability": round(rate[k], 3), "band": BAND(k),
                  "rank_change_vs_blend": int(base["rank"] - rk[c]),
                  "parts": {"ridge_half": round(float(part_ridge[i] / 2), 4),
                            "last_year_aligned_half": round(float(part_ly[i] / 2), 4)}}
        v.setdefault("models", {})["junhyeok_ridge"] = {"emerging": em}
    for row in ix["dongs"]:
        em = dj["dongs"][row["code"]]["models"]["junhyeok_ridge"]["emerging"]
        row.setdefault("models", {})["junhyeok_ridge"] = {"emerging_band": em["band"] if em else None,
                                                          "emerging_probability": em["probability"] if em else None,
                                                          "emerging_rank": em["rank"] if em else None}
    sep = (",", ":")
    (args.site / "dongs.json").write_text(json.dumps(dj, ensure_ascii=False, separators=sep), encoding="utf-8")
    (args.site / "index.json").write_text(json.dumps(ix, ensure_ascii=False, separators=sep), encoding="utf-8")
    for sample in sorted(args.site.glob("sample_*.json")):
        s = json.loads(sample.read_text(encoding="utf-8"))
        c = s["dong"]["code"]
        s["meta"] = dj["meta"]
        s["dong"].setdefault("models", {})["junhyeok_ridge"] = dj["dongs"][c]["models"]["junhyeok_ridge"]
        sample.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    top = sorted(rk, key=rk.get)[:10]
    print("rates", [round(x, 3) for x in rate], "ranked", len(ranked), "missing", missing)
    for c in top:
        print(rk[c], c, dj["dongs"][c]["name"], "blend rank", dj["dongs"][c]["emerging"]["rank"])


if __name__ == "__main__":
    main()
