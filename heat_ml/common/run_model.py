"""Run a new model (heat_ml.common.candidates.MODELS) under the team common setting, in the same file layout as
heat_ml.common.run_ridge, so heat_ml.common.score_rule --model NAME can score it against blend, ridge and baseline_v2.

python -m heat_ml.common.run_model --model NAME --correction s4 --origins masked13 [--shard 0/4]

What the selection rule needs (config/selection_rule.yaml):
  emerging  --origins masked13 under all four corrections (s4, none, legacy, daily_jan_did; check 5 uses all four)
  level     --origins pool40 under s4 (40 origins; 34 masked origins are in it only partly)
Output: heat_ml/common/runs/models/NAME/<correction>/NAME_<origin>.csv.gz (+ .json audit), one file per origin;
existing files are skipped, so shards can run in parallel and resume.
Columns: origin, unit, week_end, h, y (truth, filled in here, never passed to the model), seasonal,
seasonal_aligned_level, standalone (the model), blend_aligned_level ((standalone + seasonal_aligned_level) / 2,
the blend that made ridge v2_final best; scored too, as ridge is).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from heat_dl.s4 import DATA_END

from .candidates import MODELS
from .run_ridge import KEYS, build_panel, origin_dates

RUNS = Path(__file__).resolve().parent / "runs/models"
SEED = 42


def run_origin(panel, predict, origin):
    frame = panel.examples([origin])
    if frame.week_end.max() > DATA_END + pd.Timedelta(weeks=13):
        raise ValueError("Forecast weeks beyond the data window.")
    future = frame.drop(columns=["y"]).copy()
    np.random.seed(SEED)
    pred, audit = predict(panel, origin, future)
    pred = np.asarray(pred, dtype="float64")
    if pred.shape != (len(frame),):
        raise ValueError(f"Prediction has shape {pred.shape}; expected ({len(frame)},), one per row of `future`.")
    if not np.isfinite(pred).all() or (pred < 0).any():
        raise ValueError("Prediction must be finite and >= 0 (weekly daily-mean visits, raw scale).")
    wide = frame[[*KEYS, "h", "y", "seasonal", "seasonal_aligned_level"]].copy()
    wide["standalone"] = pred
    wide["blend_aligned_level"] = (pred + wide.seasonal_aligned_level.to_numpy()) / 2
    return wide, audit


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=sorted(MODELS), required=True)
    ap.add_argument("--correction", choices=["s4", "none", "legacy", "daily_jan_did"], required=True)
    ap.add_argument("--origins", choices=["masked13", "pool40"], default="masked13")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out", type=Path, default=None, help="default runs/models/NAME/CORRECTION")
    args = ap.parse_args()
    out = args.out or RUNS / args.model / args.correction
    out.mkdir(parents=True, exist_ok=True)
    k, n = map(int, args.shard.split("/"))
    todo = [o for o in origin_dates(args.origins)[k::n] if not (out / f"{args.model}_{o.date()}.csv.gz").is_file()]
    if not todo:
        return
    panel = build_panel(args.correction)
    for origin in todo:
        path = out / f"{args.model}_{origin.date()}.csv.gz"
        if path.is_file():
            continue
        t0 = time.time()
        wide, audit = run_origin(panel, MODELS[args.model], origin)
        tmp = path.with_suffix(".tmp.gz")
        wide.to_csv(tmp, index=False, compression="gzip")
        tmp.replace(path)
        audit = {"model": args.model, "correction": args.correction, "seconds": round(time.time() - t0, 1), **audit}
        path.with_suffix("").with_suffix(".json").write_text(json.dumps(audit, default=str))
        print(args.model, args.correction, origin.date(), audit, flush=True)


if __name__ == "__main__":
    main()
