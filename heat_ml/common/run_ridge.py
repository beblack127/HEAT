"""준혁 best ML (v2_final ridge) under the team common setting, for the selection rule (config/selection_rule.yaml).

python -m heat_ml.common.run_ridge --correction s4 --origins masked13 --out heat_ml/common/runs/s4 [--shard 0/4]

Same model, features and tuning as heat_dl/ml_reference.py (경호's re-run of run_v2_final):
  ridge|base_lag0_aligned+holiday+festival_sens+semester+semester_amp, staged tuning on the two 13-week blocks
  before the origin. Columns: standalone, blend (with the prior-year week), blend_aligned_level (best in v2_final).
Corrections of the input history (truth is always raw, scored elsewhere):
  s4             재민's S4 table (data/processed/mobility/target_2023_2025_s4.csv), as 경호 ran it
  none           heat_ml/target_2023_2025.csv, no correction
  legacy         ÷1.52 midterm correction (heat_ml LegacyPanel)
  daily_jan_did  준혁 per-dong daily correction (heat_ml DailyCorrectedPanel, refit at each origin)
Data: weeks through 2025-08-31 only (no 2025-09+ and no 2026 data).
Origins (Sunday keys; 재민 uses the Monday of the same week):
  masked13  재민's 34 masked 13-week origins (2024-03-31 .. 2025-06-01)
  pool40    재민's level-rule origins (reports/partial_pool: 40 origins, 2024-09-01 .. 2025-06-01)
One file per origin; existing files are skipped, so shards can run in parallel and resume.
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from heat_dl.s4 import DATA_END, S4_TARGET, Masked, S4Panel
from heat_ml.correction import load_daily, make_panel as heat_ml_panel
from heat_ml.data import load_target
from heat_ml.festival import FestivalMixin, with_mixins
from heat_ml.level import LevelMixin
from heat_ml.models import forecast
from heat_ml.semester import SemesterMixin

CONDITION = "base_lag0_aligned+holiday+festival_sens+semester+semester_amp"
KEYS = ["origin", "unit", "week_end"]
RAW_TARGET = Path(__file__).resolve().parents[1] / "target_2023_2025.csv"
POOL40 = ("2024-09-01", "2025-06-01")


def origin_dates(kind):
    masked = Masked(S4Panel())
    if kind == "masked13":
        return [masked.weeks[o] for o in masked.origins(13)]
    lo, hi = map(pd.Timestamp, POOL40)
    return [w for w in masked.weeks if lo <= w <= hi]


def build_panel(correction):
    if correction == "s4":
        panel = S4Panel(S4_TARGET)
    else:
        target = load_target(RAW_TARGET)
        target = target.loc[target.week_end.le(DATA_END)].copy()
        if correction.startswith("daily"):            # daily file runs to 2025-12: cut it at the same day
            daily, city = load_daily()
            panel = heat_ml_panel(correction, target, daily.loc[:DATA_END], city.loc[:DATA_END])
        else:
            panel = heat_ml_panel(correction, target)
    panel = with_mixins(panel, FestivalMixin, SemesterMixin, LevelMixin)
    panel.drop_pre_shift = False
    return panel


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--correction", choices=["s4", "none", "legacy", "daily_jan_did"], required=True)
    ap.add_argument("--origins", choices=["masked13", "pool40"], default="masked13")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    k, n = map(int, args.shard.split("/"))
    origins = origin_dates(args.origins)[k::n]
    todo = [o for o in origins if not (args.out / f"ridge_{o.date()}.csv.gz").is_file()]
    if not todo:
        return
    panel = build_panel(args.correction)
    name = f"ridge|{CONDITION}"
    for origin in todo:
        path = args.out / f"ridge_{origin.date()}.csv.gz"
        if path.is_file():
            continue
        t0 = time.time()
        frame = panel.examples([origin])
        if frame.week_end.max() > DATA_END + pd.Timedelta(weeks=13):
            raise ValueError("Forecast weeks beyond the data window.")
        wide = frame[[*KEYS, "h", "y", "seasonal", "seasonal_aligned_level"]].copy()
        pred, audit = forecast(panel, origin, "ridge", CONDITION, 1, staged=True)
        wide[f"{name}|standalone"] = pred
        wide[f"{name}|blend"] = (pred + wide.seasonal.to_numpy()) / 2
        wide[f"{name}|blend_aligned_level"] = (pred + wide.seasonal_aligned_level.to_numpy()) / 2
        tmp = path.with_suffix(".tmp.gz")
        wide.to_csv(tmp, index=False, compression="gzip")
        tmp.replace(path)
        audit = {"correction": args.correction, "seconds": round(time.time() - t0, 1), "params": audit["params"],
                 "training_rows": audit["training_rows"]}
        (args.out / f"ridge_{origin.date()}.json").write_text(json.dumps(audit, default=str))
        print(args.correction, origin.date(), audit, flush=True)


if __name__ == "__main__":
    main()
