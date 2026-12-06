"""Step-change (변화점) handling for ridge v2_final, S4 input (준혁, 2026-12-06). Plan: experiments/shift_plan_2026-12-06.md.

python -m heat_ml.common.run_shift --variant adjust --out heat_ml/common/runs/shift_adjust [--shard 0/5]
python -m heat_ml.common.run_shift --variant p7 --out heat_ml/common/runs/shift_p7 [--shard 0/5]

Change points come from heat_ml.level.detect_shifts on the S4 history as of each cutoff (no fixed dong list):
the latest step in year-on-year log share of at least 30%, with the share itself moving the same way.
  adjust  step-adjusted history: for a dong with a change at week s (as of the cutoff), weeks before s are multiplied
          by exp(shift_size), so the old regime is put on the new level. Applies to every feature, the training
          labels (training(cutoff) uses corrected(cutoff)) and the seasonal_aligned_level reference of the blend.
  p7      drop_pre_shift: training rows of a dong whose origin precedes its change point are dropped (existing P7);
          features and the blend reference unchanged.
Same model, condition and tuning as heat_ml.common.run_ridge; the same 51 origins as runs/s4. Truth stays raw.
"""

import argparse
import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from heat_dl.s4 import DATA_END, S4_TARGET, S4Panel
from heat_ml.common.run_ridge import CONDITION, KEYS
from heat_ml.festival import FestivalMixin, with_mixins
from heat_ml.level import LevelMixin, detect_shifts
from heat_ml.models import forecast
from heat_ml.semester import SemesterMixin

ROOT = Path(__file__).resolve().parents[2]


class StepAdjustMixin:
    """corrected(cutoff) with each dong's pre-change weeks moved to the post-change level (as of cutoff)."""

    @lru_cache(maxsize=256)
    def _adjusted(self, cutoff):
        base = super().corrected(cutoff)
        found = detect_shifts(base, cutoff)
        out = base.copy()
        for unit, row in found.dropna(subset=["shift_week"]).iterrows():
            out.loc[out.index < row.shift_week, unit] *= np.exp(row.shift_size)
        return out

    def corrected(self, cutoff):
        return self._adjusted(cutoff).copy()


def build(variant):
    panel = S4Panel(S4_TARGET)
    mixins = (StepAdjustMixin,) if variant == "adjust" else ()
    panel = with_mixins(panel, *mixins, FestivalMixin, SemesterMixin, LevelMixin)
    panel.drop_pre_shift = variant == "p7"
    return panel


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", choices=["adjust", "p7"], required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    k, n = map(int, args.shard.split("/"))
    origins = sorted(pd.Timestamp(p.name[6:16]) for p in (ROOT / "heat_ml/common/runs/s4").glob("ridge_*.csv.gz"))
    todo = [o for o in origins[k::n] if not (args.out / f"ridge_{o.date()}.csv.gz").is_file()]
    if not todo:
        return
    panel = build(args.variant)
    name = f"ridge|{CONDITION}"
    for origin in todo:
        t0 = time.time()
        frame = panel.examples([origin])
        if frame.week_end.max() > DATA_END + pd.Timedelta(weeks=13):
            raise ValueError("Forecast weeks beyond the data window.")
        wide = frame[[*KEYS, "h", "y", "seasonal", "seasonal_aligned_level"]].copy()
        pred, audit = forecast(panel, origin, "ridge", CONDITION, 1, staged=True)
        wide[f"{name}|standalone"] = pred
        wide[f"{name}|blend_aligned_level"] = (pred + wide.seasonal_aligned_level.to_numpy()) / 2
        path = args.out / f"ridge_{origin.date()}.csv.gz"
        tmp = path.with_suffix(".tmp.gz")
        wide.to_csv(tmp, index=False, compression="gzip")
        tmp.replace(path)
        shifted = int(panel.shifts(origin).shift_week.notna().sum()) if args.variant == "p7" else int(
            detect_shifts(S4Panel.corrected(panel, origin), origin).shift_week.notna().sum())
        audit = {"variant": args.variant, "seconds": round(time.time() - t0, 1), "params": audit["params"],
                 "training_rows": audit["training_rows"], "dongs_with_shift": shifted}
        (args.out / f"ridge_{origin.date()}.json").write_text(json.dumps(audit, default=str))
        print(args.variant, origin.date(), audit, flush=True)


if __name__ == "__main__":
    main()
