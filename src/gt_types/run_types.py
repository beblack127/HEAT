"""실험 3 실행 (config/type_plan.yaml). run_ridge_extra.py와 같은 출력 형식.

python -m src.gt_types.run_types --variant a_ens --correction s4 --out runs/types/a_ens/s4
python -m src.gt_types.run_types --variant b_inter --correction s4 --out runs/types/b_inter/s4

a_ens  : k=3,4,5,6 각 묶음에서 유형마다 ridge(챔피언 조건·튜닝)를 따로 학습 → 네 묶음 예측 평균
b_inter: 전체 ridge + k=4 유형 × (lag0, target_lag52_aligned, h) 상호작용 열
열 이름: ridge|<CONDITION>+<variant>|{standalone, blend, blend_aligned_level}
채점: python -m src.search_v2.score_search --runs runs/types/<variant> --cols <variant> --name ... --out ...
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from heat_dl.s4 import DATA_END
from heat_ml import models
from heat_ml.common.run_ridge import CONDITION, KEYS, build_panel, origin_dates
from heat_ml.festival import with_mixins
from heat_ml.models import forecast

ROOT = Path(__file__).resolve().parents[2]
TYPES = pd.read_csv(ROOT / "data/processed/types/dong_types.csv", dtype={"unit": str}).set_index("unit")
KS = ("k3", "k4", "k5", "k6")
INTER_K = "k4"
INTER_BASE = ("lag0", "target_lag52_aligned", "h")
INTER_COLS = tuple(f"t{j}_{c}" for j in sorted(TYPES[INTER_K].unique())[1:] for c in INTER_BASE)
models.EXTRA_GROUPS["b_inter"] = INTER_COLS
models.EXTRA_GROUPS["a_ens"] = ()


class TypeMixin:
    """examples를 한 번 만들어 두고(cache), subset이 정해지면 그 단위만 돌려준다. b_inter면 상호작용 열을 붙인다."""
    subset = None
    inter = False

    def examples(self, origins, label_cutoff=None):
        cache = self.__dict__.setdefault("_ex_cache", {})
        key = (tuple(pd.DatetimeIndex(origins)), label_cutoff)
        if key not in cache:
            frame = super().examples(origins, label_cutoff)
            if self.inter and not frame.empty:
                t = TYPES[INTER_K].reindex(frame.unit).to_numpy()
                for j in sorted(TYPES[INTER_K].unique())[1:]:
                    on = (t == j).astype(float)
                    for c in INTER_BASE:
                        frame[f"t{j}_{c}"] = frame[c].to_numpy() * on
            cache.clear() if len(cache) > 6 else None
            cache[key] = frame
        frame = cache[key]
        if self.subset is None or frame.empty:
            return frame
        return frame.loc[frame.unit.isin(self.subset)].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", choices=["a_ens", "b_inter"], required=True)
    ap.add_argument("--correction", choices=["s4", "none", "legacy", "daily_jan_did"], required=True)
    ap.add_argument("--origins", choices=["masked13", "pool40"], default="masked13")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    todo = [o for o in origin_dates(a.origins) if not (a.out / f"ridge_{o.date()}.csv.gz").is_file()]
    if not todo:
        return
    panel = with_mixins(build_panel(a.correction), TypeMixin)
    panel.inter = a.variant == "b_inter"
    c = f"{CONDITION}+{a.variant}"
    name = f"ridge|{c}"
    for origin in todo:
        path = a.out / f"ridge_{origin.date()}.csv.gz"
        t0 = time.time()
        panel.subset = None
        frame = panel.examples([origin])
        if frame.week_end.max() > DATA_END + pd.Timedelta(weeks=13):
            raise ValueError("Forecast weeks beyond the data window.")
        wide = frame[[*KEYS, "h", "y", "seasonal", "seasonal_aligned_level"]].copy()
        audit = {}
        if a.variant == "b_inter":
            pred, au = forecast(panel, origin, "ridge", CONDITION + "+b_inter", 1, staged=True)
            audit = {"all": au["params"]}
        else:
            preds = []
            for k in KS:
                p = pd.Series(np.nan, index=pd.MultiIndex.from_frame(frame[["unit", "week_end"]]))
                for j, units in TYPES.groupby(k).groups.items():
                    panel.subset = set(units)
                    sub = panel.examples([origin])
                    pj, au = forecast(panel, origin, "ridge", CONDITION, 1, staged=True)
                    p.loc[pd.MultiIndex.from_frame(sub[["unit", "week_end"]])] = pj
                    audit[f"{k}_{j}"] = au["params"]
                panel.subset = None
                preds.append(p.to_numpy())
            pred = np.nanmean(np.vstack(preds), axis=0)
        assert np.isfinite(pred).all()
        wide[f"{name}|standalone"] = pred
        wide[f"{name}|blend"] = (pred + wide.seasonal.to_numpy()) / 2
        wide[f"{name}|blend_aligned_level"] = (pred + wide.seasonal_aligned_level.to_numpy()) / 2
        tmp = path.with_suffix(".tmp.gz")
        wide.to_csv(tmp, index=False, compression="gzip")
        tmp.replace(path)
        (a.out / f"ridge_{origin.date()}.json").write_text(json.dumps(
            {"variant": a.variant, "correction": a.correction, "seconds": round(time.time() - t0, 1), "params": audit},
            default=str))
        print(a.variant, a.correction, origin.date(), round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
