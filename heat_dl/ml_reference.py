"""준혁's best heat_ml model (v2_final ridge) re-run under the team common setting, for the DL comparison.

python -m heat_dl.ml_reference --out heat_dl/runs/s4_masked/ml_ref
Same panel as heat_dl.run_common (S4 input via S4Panel, raw truth, data through 2025-08-31), same 13-week
origins (재민's masked origins). Model, features and tuning are heat_ml's own code unchanged
(heat_ml.models.forecast, staged=True, ridge alpha grid on the two 13-week blocks before the origin):
  ridge|base_lag0_aligned+holiday+festival_sens+semester+semester_amp, columns standalone / blend (with the
  prior-year week) / blend_aligned_level (with the festival-aligned, level-adjusted prior-year week; this was
  준혁's best in run_v2_final).
One checkpoint file per origin.
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from heat_ml.festival import FestivalMixin, with_mixins
from heat_ml.level import LevelMixin
from heat_ml.models import forecast
from heat_ml.semester import SemesterMixin

from .s4 import S4_TARGET, Masked, make_panel

CONDITION = "base_lag0_aligned+holiday+festival_sens+semester+semester_amp"
KEYS = ["origin", "unit", "week_end"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--correction", default="none")
    ap.add_argument("--target", type=Path, default=S4_TARGET)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    panel = make_panel(args.correction, args.target)
    masked = Masked(panel)
    origins = [masked.weeks[o] for o in masked.origins(13)]
    panel = with_mixins(panel, FestivalMixin, SemesterMixin, LevelMixin)
    panel.drop_pre_shift = False
    for origin in origins:
        path = args.out / f"ridge_{origin.date()}.csv.gz"
        if path.is_file():
            continue
        t0 = time.time()
        frame = panel.examples([origin])
        wide = frame[[*KEYS, "h", "y", "seasonal", "seasonal_aligned_level"]].copy()
        pred, audit = forecast(panel, origin, "ridge", CONDITION, 1, staged=True)
        name = f"ridge|{CONDITION}"
        wide[f"{name}|standalone"] = pred
        wide[f"{name}|blend"] = (pred + wide.seasonal.to_numpy()) / 2
        wide[f"{name}|blend_aligned_level"] = (pred + wide.seasonal_aligned_level.to_numpy()) / 2
        wide.to_csv(path, index=False, compression="gzip")
        audit = {"seconds": round(time.time() - t0, 1), "params": audit["params"], "training_rows": audit["training_rows"]}
        (args.out / f"ridge_{origin.date()}.json").write_text(json.dumps(audit, default=str))
        print(origin.date(), audit, flush=True)


if __name__ == "__main__":
    main()
