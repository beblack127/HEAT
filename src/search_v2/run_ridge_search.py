"""후보: 준혁 ridge v2_final + 검색 피처 (config/search_plan.yaml models.candidate).

python -m src.search_v2.run_ridge_search --version V0 --correction s4 --origins masked13 --out runs/search_v2/V0/s4 [--shard 0/2]
  --placebo-seed 42 : 검색 지수를 규모 하한 318개 동 사이에서 무작위로 섞어 배정(위약)
heat_ml/common/run_ridge.py와 같은 패널·튜닝·출력 열. 조건에 검색 열 5개만 더한다.
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd

from heat_dl.s4 import DATA_END, Masked, S4Panel
from heat_ml.common.run_ridge import CONDITION, KEYS, build_panel, origin_dates
from heat_ml.festival import with_mixins
from heat_ml.models import forecast
from heat_ml.search import SEARCH_COLUMNS, SearchMixin, load_share

ROOT = Path(__file__).resolve().parents[2]
COND = CONDITION + "".join(f"+{c}" for c in SEARCH_COLUMNS)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--version", required=True)
    ap.add_argument("--correction", choices=["s4", "none", "legacy", "daily_jan_did"], required=True)
    ap.add_argument("--origins", choices=["masked13", "pool40"], default="masked13")
    ap.add_argument("--placebo-seed", type=int, default=None)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    k, n = map(int, a.shard.split("/"))
    todo = [o for o in origin_dates(a.origins)[k::n] if not (a.out / f"ridge_{o.date()}.csv.gz").is_file()]
    if not todo:
        return
    perm_units = list(Masked(S4Panel()).kdongs) if a.placebo_seed is not None else None
    share = load_share(ROOT / f"data/processed/search_v2/dong_share_{a.version}.csv.gz", a.placebo_seed, perm_units)
    panel = build_panel(a.correction)
    panel = with_mixins(panel, SearchMixin)
    panel.search_share = share.reindex(columns=panel.units)
    name = f"ridge|{COND}"
    for origin in todo:
        path = a.out / f"ridge_{origin.date()}.csv.gz"
        t0 = time.time()
        frame = panel.examples([origin])
        if frame.week_end.max() > DATA_END + pd.Timedelta(weeks=13):
            raise ValueError("Forecast weeks beyond the data window.")
        wide = frame[[*KEYS, "h", "y", "seasonal", "seasonal_aligned_level"]].copy()
        pred, audit = forecast(panel, origin, "ridge", COND, 1, staged=True)
        wide[f"{name}|standalone"] = pred
        wide[f"{name}|blend"] = (pred + wide.seasonal.to_numpy()) / 2
        wide[f"{name}|blend_aligned_level"] = (pred + wide.seasonal_aligned_level.to_numpy()) / 2
        tmp = path.with_suffix(".tmp.gz")
        wide.to_csv(tmp, index=False, compression="gzip")
        tmp.replace(path)
        last = max(v for o, v in panel.search_lag_log.items() if o <= origin)
        audit = {"version": a.version, "placebo_seed": a.placebo_seed, "correction": a.correction,
                 "seconds": round(time.time() - t0, 1), "params": audit["params"], "training_rows": audit["training_rows"],
                 "last_search_week_used": str(panel.search_lag_log[origin].date()),
                 "lag_ok_all_origins_seen": all(v <= o - pd.Timedelta(days=7) for o, v in panel.search_lag_log.items()),
                 "max_search_week_seen": str(last.date())}
        (a.out / f"ridge_{origin.date()}.json").write_text(json.dumps(audit, default=str))
        print(a.version, a.correction, origin.date(), audit["seconds"], audit["params"], flush=True)


if __name__ == "__main__":
    main()
