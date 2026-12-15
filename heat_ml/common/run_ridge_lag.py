"""준혁 ridge v2_final under the release lag (config/release_lag_plan.yaml).

python -m heat_ml.common.run_ridge_lag --mode fill_lastyear --shard 0/4
Origins: the 34 masked 13-week origins and the 40 level-rule origins (51 in all), S4 input, data to 2025-08-31.
Writes heat_ml/common/runs/s4_lag_<mode>/ridge_<origin>.csv.gz (same columns as run_ridge.py) and a json audit with
the last training label and the last published week, so every run can be checked against the release rule.
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from .release_lag import MODES, check_calendar, forecast_lag, lag_panel
from .run_ridge import CONDITION, origin_dates

ROOT = Path(__file__).resolve().parents[2]
NAME = f"ridge|{CONDITION}"
KEYS = ["origin", "unit", "week_end"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=MODES, required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--only", help="one origin (Sunday), for a smoke test")
    args = ap.parse_args()
    check_calendar()
    out = ROOT / f"heat_ml/common/runs/s4_lag_{args.mode}"
    out.mkdir(parents=True, exist_ok=True)
    origins = sorted(set(origin_dates("masked13")) | set(origin_dates("pool40")))
    if args.only:
        origins = [pd.Timestamp(args.only)]
    k, n = map(int, args.shard.split("/"))
    todo = [o for o in origins[k::n] if not (out / f"ridge_{o.date()}.csv.gz").is_file()]
    if not todo:
        return
    panel = lag_panel(args.mode)
    for origin in todo:
        t0 = time.time()
        pred, future, audit = forecast_lag(panel, origin, CONDITION)
        wide = future[[*KEYS, "h", "y", "seasonal", "seasonal_aligned_level"]].copy()
        wide[f"{NAME}|standalone"] = pred
        wide[f"{NAME}|blend"] = (pred + wide.seasonal.to_numpy()) / 2
        wide[f"{NAME}|blend_aligned_level"] = (pred + wide.seasonal_aligned_level.to_numpy()) / 2
        path = out / f"ridge_{origin.date()}.csv.gz"
        tmp = path.with_suffix(".tmp.gz")
        wide.to_csv(tmp, index=False, compression="gzip")
        tmp.replace(path)
        audit.update(mode=args.mode, seconds=round(time.time() - t0, 1))
        (out / f"ridge_{origin.date()}.json").write_text(json.dumps(audit, default=str))
        print(args.mode, origin.date(), audit, flush=True)


if __name__ == "__main__":
    main()
