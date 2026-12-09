"""Extend 재민's S4 table with the 2026 test weeks (config/final_test_2026.yaml), 준혁 2026-12-09.

  python -m heat_ml.common.build_target_2026 --zips ../data            # after the freeze commit only
  python -m heat_ml.common.build_target_2026 --zips ../data --check    # 2025-09-01..2025-12-28 vs the S4 table

Weeks 2025-12-29 .. 2026-10-25 (Monday..Sunday) are built from the monthly living-mobility zips
(seoul_purpose_admdong1_in_YYYYMM.zip, 20-39, purposes 4+5+7) with heat_ml.data.prepare_mobility, the same
aggregation as the existing table. 2026 has no anomaly window, so y = y_raw, s4_ratio = 1; flag_source_2025_09 = 1
(after the 2025-09 source change). The output is the S4 table plus these rows:
  data/processed/mobility/target_2023_2026_s4.csv   (local only: never commit mobility data)
Then run the test with HEAT_S4_TARGET=<that file> HEAT_DATA_END=2026-10-25.

Stops (no file written) when a unit of the S4 table has a missing or short week in 2026 or an unknown code shows up:
config/final_test_2026.yaml says such dongs are dropped from the test, which is then a recorded decision, not an
automatic one. The list goes to <out>.problems.json.
--check rebuilds 2025-09-01..2025-12-28 (already in the S4 table, read as input under the agreed test design) and
compares it with the table's raw values: the aggregation must match exactly. It reads no 2026 file.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from heat_ml.data import prepare_mobility

ROOT = Path(__file__).resolve().parents[2]
S4 = ROOT / "data/processed/mobility/target_2023_2025_s4.csv"
OUT = ROOT / "data/processed/mobility/target_2023_2026_s4.csv"
FIRST, LAST = "2025-12-29", "2026-10-25"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zips", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    base = pd.read_csv(S4, dtype={"unit": str}, parse_dates=["week_end"])
    if base.week_end.max() != pd.Timestamp("2025-12-28"):
        raise SystemExit(f"S4 table ends {base.week_end.max().date()}, expected 2025-12-28")
    units = sorted(base.unit.unique())

    if a.check:
        new = prepare_mobility(a.zips, "2025-09-01", "2025-12-28")
        m = new.merge(base, on=["unit", "week_end"], suffixes=("", "_s4"))
        rel = np.abs(m.y - m.y_raw) / m.y_raw.clip(lower=1)
        print(json.dumps({"rows_new": len(new), "rows_matched": len(m), "units_matched": int(m.unit.nunique()),
                          "max_rel_diff_y": float(rel.max()), "max_rel_diff_seoul":
                          float((np.abs(m.seoul_y - m.seoul_y_raw) / m.seoul_y_raw).max())}, indent=1))
        return

    new = prepare_mobility(a.zips, FIRST, LAST)
    weeks = pd.date_range(pd.Timestamp(FIRST) + pd.Timedelta(days=6), LAST, freq="W-SUN")
    grid = pd.MultiIndex.from_product([units, weeks], names=["unit", "week_end"])
    full = new.set_index(["unit", "week_end"]).reindex(grid)
    problems = {
        "unknown_units": sorted(set(new.unit) - set(units)),
        "units_with_missing_or_short_weeks": sorted(full.loc[full.y.isna() | full.n_days.lt(7)].index
                                                    .get_level_values(0).unique()),
        "weeks_without_seoul_total": [str(w.date()) for w in weeks if w not in set(new.week_end)],
    }
    if any(problems.values()):
        a.out.with_suffix(".problems.json").write_text(json.dumps(problems, ensure_ascii=False, indent=1))
        raise SystemExit(f"stopped: {', '.join(k for k, v in problems.items() if v)} (see {a.out.with_suffix('.problems.json')})")
    add = full.reset_index()
    add = add.assign(y_raw=add.y, seoul_y_raw=add.seoul_y, s4_ratio=1.0, flag_source_2025_09=1)[base.columns]
    outf = pd.concat([base, add], ignore_index=True).sort_values(["unit", "week_end"])
    outf.to_csv(a.out, index=False, float_format="%.6f", date_format="%Y-%m-%d")
    print(f"wrote {a.out}: {len(add)} rows added, weeks {weeks[0].date()}..{weeks[-1].date()}, {len(units)} units")


if __name__ == "__main__":
    main()
