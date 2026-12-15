"""Validate a weekly table or extend an S4 table from monthly mobility ZIPs."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .settings import Settings

REQUIRED = ["unit", "week_end", "y", "seoul_y", "n_days", "y_raw", "seoul_y_raw"]


def read_weekly(path):
    frame = pd.read_csv(path, dtype={"unit": str}, parse_dates=["week_end"])
    missing = sorted(set(REQUIRED) - set(frame))
    if missing:
        raise ValueError(f"Missing columns in {path}: {', '.join(missing)}")
    if frame.empty or frame[REQUIRED].isna().any().any():
        raise ValueError(f"{path} contains empty or incomplete weekly observations.")
    if not frame.week_end.dt.day_of_week.eq(6).all() or frame.duplicated(["unit", "week_end"]).any():
        raise ValueError("Weekly keys must be unique unit/Sunday pairs.")
    counts = frame.groupby("week_end").unit.nunique()
    weeks = pd.date_range(frame.week_end.min(), frame.week_end.max(), freq="W-SUN")
    if not counts.index.equals(weeks) or not counts.eq(frame.unit.nunique()).all():
        raise ValueError("The weekly table is missing a week or an administrative dong.")
    values = frame[["y", "seoul_y", "y_raw", "seoul_y_raw"]].to_numpy()
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Mobility values must be finite and nonnegative.")
    return frame


def check_end(frame, end):
    if frame.week_end.max() != end:
        raise ValueError(f"Expected data through {end.date()}, found {frame.week_end.max().date()}.")


def extend(base, directory, end):
    from heat_ml.data import prepare_mobility

    first = base.week_end.max() + pd.Timedelta(days=1)
    if first > end:
        raise ValueError("The base table must end before the requested cutoff.")
    new = prepare_mobility(directory, first, end)
    weeks = pd.date_range(first, end, freq="W-SUN")
    units = sorted(base.unit.unique())
    grid = pd.MultiIndex.from_product([units, weeks], names=["unit", "week_end"])
    if set(new.unit) - set(units):
        raise ValueError("The new input contains unrecognized administrative dongs.")
    new = new.set_index(["unit", "week_end"]).reindex(grid).reset_index()
    if not new.n_days.eq(7).all() or not np.isfinite(new[["y", "seoul_y"]]).all().all():
        raise ValueError("The appended weeks contain incomplete observations.")
    new = new.assign(y_raw=new.y, seoul_y_raw=new.seoul_y, s4_ratio=1.0, flag_source_2025_09=1)
    return pd.concat([base, new[base.columns]], ignore_index=True).sort_values(["unit", "week_end"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--input", type=Path, help="Override the packaged weekly table.")
    parser.add_argument("--zips", type=Path, help="Monthly ZIP directory for rebuilding the table.")
    parser.add_argument("--base", type=Path, help="Optional S4 table to extend.")
    parser.add_argument("--output", type=Path, help="Where to write the prepared table.")
    args = parser.parse_args()
    settings = Settings.load(args.config)
    if args.zips:
        if not args.output or args.input:
            parser.error("--zips requires --output and cannot be combined with --input.")
        settings.initialize()
        default_base = (settings.target.parent / "target_2023_2026_s4.csv" if settings.mode == "live"
                        else settings.reference_dir / "target_2023_2025_s4.csv")
        frame = extend(read_weekly(args.base or default_base), args.zips, settings.data_end)
    else:
        if args.base:
            parser.error("--base requires --zips.")
        frame = read_weekly(args.input or settings.target)
    check_end(frame, settings.data_end)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        options = {"float_format": "%.6f"} if args.zips and settings.mode == "test" else {}
        frame.to_csv(args.output, index=False, date_format="%Y-%m-%d", **options)
    print(f"{len(frame):,} rows, {frame.unit.nunique()} dongs, through {settings.data_end.date()}")


if __name__ == "__main__":
    main()
