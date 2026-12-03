"""챔피언 + 추가 피처 (config/extra_plan.yaml). run_ridge_search.py와 같은 출력.

python -m src.search_v2.run_ridge_extra --variant R --correction s4 --out runs/extra/R/s4 [--placebo-seed 42]
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd

from heat_dl.s4 import DATA_END, Masked, S4Panel
from heat_ml.common.run_ridge import CONDITION, KEYS, build_panel, origin_dates
from heat_ml.extra import ExtraMixin, load_opens
from heat_ml.festival import with_mixins
from heat_ml.models import forecast

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = {"R": ["rev_yoy26", "rev_yoy39"], "O": ["open_yoy"], "RO": ["rev_yoy26", "rev_yoy39", "open_yoy"]}


def cond(variant):
    return CONDITION + "".join(f"+{c}" for c in VARIANTS[variant])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", choices=list(VARIANTS), required=True)
    ap.add_argument("--correction", choices=["s4", "none", "legacy", "daily_jan_did"], required=True)
    ap.add_argument("--origins", choices=["masked13", "pool40"], default="masked13")
    ap.add_argument("--placebo-seed", type=int, default=None)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    todo = [o for o in origin_dates(a.origins) if not (a.out / f"ridge_{o.date()}.csv.gz").is_file()]
    if not todo:
        return
    perm = list(Masked(S4Panel()).kdongs) if a.placebo_seed is not None else None
    panel = with_mixins(build_panel(a.correction), ExtraMixin)
    panel.extra_cols = VARIANTS[a.variant]
    panel.opens = load_opens(ROOT / "data/processed/search_v2/opens_weekly.csv.gz", a.placebo_seed, perm)
    c = cond(a.variant)
    name = f"ridge|{c}"
    for origin in todo:
        path = a.out / f"ridge_{origin.date()}.csv.gz"
        t0 = time.time()
        frame = panel.examples([origin])
        if frame.week_end.max() > DATA_END + pd.Timedelta(weeks=13):
            raise ValueError("Forecast weeks beyond the data window.")
        wide = frame[[*KEYS, "h", "y", "seasonal", "seasonal_aligned_level"]].copy()
        pred, audit = forecast(panel, origin, "ridge", c, 1, staged=True)
        wide[f"{name}|standalone"] = pred
        wide[f"{name}|blend"] = (pred + wide.seasonal.to_numpy()) / 2
        wide[f"{name}|blend_aligned_level"] = (pred + wide.seasonal_aligned_level.to_numpy()) / 2
        tmp = path.with_suffix(".tmp.gz")
        wide.to_csv(tmp, index=False, compression="gzip")
        tmp.replace(path)
        (a.out / f"ridge_{origin.date()}.json").write_text(json.dumps(
            {"variant": a.variant, "placebo_seed": a.placebo_seed, "correction": a.correction,
             "seconds": round(time.time() - t0, 1), "params": audit["params"], "training_rows": audit["training_rows"]}, default=str))
        print(a.variant, a.correction, origin.date(), round(time.time() - t0, 1), audit["params"], flush=True)


if __name__ == "__main__":
    main()
