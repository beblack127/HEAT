"""ridge v2_final under the release lag with a K-week level_ratio window (config/dl_lag_plan.yaml, 재현 request).

python -m heat_ml.common.run_ridge_lag_level --mode fill_lastyear --level 4 --shard 0/2
Same as run_ridge_lag.py (lag_panel + forecast_lag, 51 origins) except heat_ml.level.level_ratio uses the last K
weeks (and the same K weeks a year earlier) instead of 13. Writes heat_ml/common/runs/s4_lag_<mode>_lvl<K>/.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import heat_ml.level as LV
from heat_ml.data import WEEK

from .release_lag import MODES, check_calendar, forecast_lag, lag_panel
from .run_ridge import CONDITION, origin_dates

ROOT = Path(__file__).resolve().parents[2]
NAME = f"ridge|{CONDITION}"
KEYS = ["origin", "unit", "week_end"]


def patch_level(K):
    def level_ratio(history, origin):
        recent = history.loc[origin - (K - 1) * WEEK:origin]
        earlier = history.loc[origin - (52 + K - 1) * WEEK:origin - 52 * WEEK]
        if len(recent) < K or len(earlier) < K:
            return pd.Series(np.nan, index=history.columns)
        full = recent.notna().sum().eq(K) & earlier.notna().sum().eq(K)
        return np.log(recent.mean() / earlier.mean()).where(full)
    LV.level_ratio = level_ratio


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=[*MODES, "none"], required=True)
    ap.add_argument("--level", type=int, default=4)
    ap.add_argument("--shard", default="0/1")
    args = ap.parse_args()
    check_calendar()
    patch_level(args.level)
    out = ROOT / f"heat_ml/common/runs/s4_lag_{args.mode}_lvl{args.level}"
    out.mkdir(parents=True, exist_ok=True)
    origins = sorted(set(origin_dates("masked13")) | set(origin_dates("pool40")))
    k, n = map(int, args.shard.split("/"))
    todo = [o for o in origins[k::n] if not (out / f"ridge_{o.date()}.csv.gz").is_file()]
    if not todo:
        return
    if args.mode == "none":
        from heat_ml.models import forecast
        from .run_ridge import build_panel
        panel = build_panel("s4")
    else:
        panel = lag_panel(args.mode)
    for origin in todo:
        t0 = time.time()
        if args.mode == "none":
            future = panel.examples([origin])
            pred, audit = forecast(panel, origin, "ridge", CONDITION, 1, staged=True)
        else:
            pred, future, audit = forecast_lag(panel, origin, CONDITION)
        wide = future[[*KEYS, "h", "y", "seasonal", "seasonal_aligned_level"]].copy()
        wide[f"{NAME}|standalone"] = pred
        wide[f"{NAME}|blend"] = (pred + wide.seasonal.to_numpy()) / 2
        wide[f"{NAME}|blend_aligned_level"] = (pred + wide.seasonal_aligned_level.to_numpy()) / 2
        path = out / f"ridge_{origin.date()}.csv.gz"
        tmp = path.with_suffix(".tmp.gz")
        wide.to_csv(tmp, index=False, compression="gzip")
        tmp.replace(path)
        audit.update(mode=args.mode, level=args.level, seconds=round(time.time() - t0, 1))
        (out / f"ridge_{origin.date()}.json").write_text(json.dumps(audit, default=str))
        print(args.mode, origin.date(), audit, flush=True)


if __name__ == "__main__":
    main()
