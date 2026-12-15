"""Export v2_ly and ref_adjust as forecast files in the common format (재현 experiment 4, 2026-12-06 thread "상세 2").

python -m heat_ml.common.export_common

Format: heat_ml/<model>/runs/s4_lag_fill_lastyear/ridge_<origin>.csv.gz, one file per origin, columns
origin, unit, week_end, h, y + forecast columns; the LAST column is the model's forecast (daily mean arrivals).
A json of the same name records the last training label week, the last published week and the parameters.
Release lag fill_lastyear, data to 2025-08-31, nothing refit: the numbers are the ones already scored.

  ref_adjust  heat_ml.common.score_shift_lag: (ridge v2_final standalone + step-adjusted reference) / 2, 51 origins,
              426 units (the saved ridge runs). Check: level WAPE equals reports/shift/release_lag.
  v2_ly       heat_ml.common.score_v2_shift: baseline_v2 with the step-adjusted last-year value. Defined where
              baseline_v2 is (the 40 level origins, 2024-09-01..2025-06-01; it needs earlier origins to fit w_j) and on
              재민's 424 dongs. Written for all 13 weeks: the masked weeks use the same w_j (w_j is fit on unmasked
              weeks only, as before), so unmasked weeks equal the scored numbers. Check: level WAPE equals
              reports/shift/baseline_v2.
ridge+event is already in this format: heat_ml/common/runs/s4_lag_fill_lastyear_event/.
"""

import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from heat_dl.s4 import LAG, Masked, S4Panel
from src.gt_refine.panel import holiday_ref_week

from .release_lag import last_known_week
from .score_lag import LagHistory
from .score_rule import load_runs
from .score_shift_lag import forecasts as ref_forecasts
from .score_v2_shift import make

ROOT = Path(__file__).resolve().parents[2]
MODE, H, LAM = "fill_lastyear", 13, 4
KEYS = ["origin", "unit", "week_end", "h", "y"]


def write(path, frame, audit):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.gz")
    frame.to_csv(tmp, index=False, compression="gzip")
    tmp.replace(path)
    path.with_suffix("").with_suffix(".json").write_text(json.dumps(audit, default=str))


def wape(frame, col, M, origin):
    o = int(M.weeks.get_loc(origin))
    t = np.arange(o + 1, o + H + 1)
    keep = ~np.isin(M.dongs, list(M.transfer_affected(o, H)))
    P = frame.pivot(index="h", columns="unit", values=col).reindex(columns=M.dongs).to_numpy(float)
    sel = (~M.mask[t])[:, None] & keep[None, :] & np.isfinite(P)
    Y = M.W[t]
    return 100 * float(np.abs(Y - P)[sel].sum() / Y[sel].sum())


def main():
    panel = S4Panel()
    M = Masked(panel)
    units = list(panel.units)
    runs = load_runs(ROOT / f"heat_ml/common/runs/s4_lag_{MODE}")
    level_origins = sorted(pd.read_csv(ROOT / "reports/release_lag/level_by_origin.csv", parse_dates=["origin"])
                           .query("mode == 'none'").origin.unique())
    checks = {}

    # ref_adjust: 51 origins, 426 units
    F, _ = ref_forecasts(MODE, units)
    out = ROOT / f"heat_ml/ref_adjust/runs/s4_lag_{MODE}"
    w = []
    for origin, (preds, shifted) in F.items():
        f = runs[origin]
        frame = f[KEYS].copy()
        P = preds["ref_adjust"]                              # 13 x units, rows h = 1..13
        frame["ref_adjust"] = P[f.h.to_numpy() - 1, [units.index(u) for u in f.unit]]
        audit = json.loads((ROOT / f"heat_ml/common/runs/s4_lag_{MODE}/ridge_{origin.date()}.json").read_text())
        audit.update(model="ref_adjust", ridge="ridge v2_final standalone (saved run)", shifted_dongs=len(shifted))
        write(out / f"ridge_{origin.date()}.csv.gz", frame, audit)
        if origin in level_origins:
            w.append(wape(frame, "ref_adjust", M, origin))
    checks["ref_adjust"] = {"files": len(F), "level_wape_mean": round(float(np.mean(w)), 4)}

    # v2_ly: the 40 level origins, 424 dongs, all 13 weeks
    LH = LagHistory(M)
    _, factor, info_end = make(panel, M, LH)
    weeks, W, n = M.weeks, M.W, M.n
    widx = {x: i for i, x in enumerate(weeks)}
    ref = lambda t: widx[pd.Timestamp(holiday_ref_week((weeks[t] - timedelta(days=6)).date())) + timedelta(days=6)]
    m23 = W[[i for i, x in enumerate(weeks) if x.year == 2023]].mean(0)
    L = {}
    for o in range(LAG + 12, n - H):
        T = [t for t in range(o + 1, o + H + 1) if not M.mask[t]]
        if not T:
            continue
        X, e = LH.at(o, MODE)
        f = factor(info_end(o, MODE))[0]
        L[o] = (np.nanmean(X[e - 12:e + 1], axis=0), (M.C * f)[[ref(t) for t in T]], W[T], T, f)
    out = ROOT / f"heat_ml/v2_ly/runs/s4_lag_{MODE}"
    w = []
    for origin in level_origins:
        o = int(weeks.get_loc(origin))
        a = info_end(o, MODE)
        tr = [p for p in L if p + H <= a]
        D = np.vstack([(L[p][1] - L[p][0]) / m23 for p in tr])
        E = np.vstack([(L[p][2] - L[p][0]) / m23 for p in tr])
        num, S = (D * E).sum(0), (D ** 2).sum(0)
        cg = num.sum() / S.sum()
        wj = cg + S / (S + LAM * np.median(S)) * (num / S - cg)
        Mo, f = L[o][0], L[o][4]
        rows = []
        for h in range(1, H + 1):
            t = o + h
            ly = (M.C * f)[ref(t)]
            rows.append(pd.DataFrame({"origin": origin, "unit": M.dongs, "week_end": weeks[t], "h": h, "y": W[t],
                                      "v2_ly": Mo + wj * (ly - Mo)}))
        frame = pd.concat(rows, ignore_index=True)
        audit = {"model": "v2_ly", "known_week": str(last_known_week(origin).date()),
                 "last_label": str(weeks[max(tr) + H].date()), "fit_origins": len(tr), "lam": LAM,
                 "shifted_dongs": len(factor(a)[1]), "mode": MODE}
        write(out / f"ridge_{origin.date()}.csv.gz", frame, audit)
        w.append(wape(frame, "v2_ly", M, origin))
    checks["v2_ly"] = {"files": len(level_origins), "level_wape_mean": round(float(np.mean(w)), 4)}

    ref_r = pd.read_csv(ROOT / "reports/shift/release_lag/level_by_origin.csv")
    ref_v = pd.read_csv(ROOT / "reports/shift/baseline_v2/level_by_origin.csv")
    checks["expected"] = {
        "ref_adjust": round(float(ref_r.query("mode == @MODE and part == 'all' and candidate == 'ref_adjust'").wape.mean()), 4),
        "v2_ly": round(float(ref_v.query("mode == @MODE and part == 'all' and candidate == 'v2_ly'").wape.mean()), 4)}
    print(json.dumps(checks, indent=1))


if __name__ == "__main__":
    main()
