"""Export the local inputs for the final HEAT map."""

import argparse
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from heat_ml.common import final_test as ft
from heat_ml.common.score_v2_shift import make
from heat_ml.common.release_lag import last_known_week
from heat_ml.data import prepare_mobility
from src.gt_refine.panel import holiday_ref_week

SITE = Path("data/processed/site")
COLS = ["origin", "unit", "week_end", "h", "y", "pred"]


def aggregate(zips):
    root = Path("data/processed/mobility")
    base = pd.read_csv(root/"target_2023_2026_s4.csv", dtype={"unit": str}, parse_dates=["week_end"])
    if base.week_end.max() != pd.Timestamp("2026-10-25"):
        raise ValueError("Expected the frozen test target through 2026-10-25")
    new = prepare_mobility(zips, "2026-10-26", "2026-11-29")
    units = sorted(base.unit.unique())
    weeks = pd.date_range("2026-11-01", "2026-11-29", freq="W-SUN")
    if len(units) != 426 or set(new.unit) - set(units):
        raise ValueError("Unexpected administrative dong membership")
    grid = pd.MultiIndex.from_product([units, weeks], names=["unit", "week_end"])
    new = new.set_index(["unit", "week_end"]).reindex(grid).reset_index()
    if not new.n_days.eq(7).all() or not np.isfinite(new[["y", "seoul_y"]]).all().all():
        raise ValueError("Incomplete or non-finite November observations")
    new = new.assign(y_raw=new.y, seoul_y_raw=new.seoul_y, s4_ratio=1.0, flag_source_2025_09=1)
    full = pd.concat([base, new[base.columns]], ignore_index=True)
    if full.duplicated(["unit", "week_end"]).any():
        raise ValueError("Duplicate dong/week observations")
    full.to_csv(root/"target_2023_2026_site_s4.csv", index=False)
    SITE.mkdir(exist_ok=True)
    full[["week_end", "unit", "y", "y_raw"]].to_csv(SITE/"weekly_truth.csv.gz", index=False)
    print(f"Extended the frozen target by {len(new)} rows and exported {len(full)} observations")


def write(frame, path, size, *, masked=False):
    assert len(frame) == size and not frame.duplicated(["origin", "unit", "week_end"]).any()
    assert np.isfinite(frame.pred.dropna()).all()
    assert masked or frame.pred.notna().all()
    path.parent.mkdir(parents=True, exist_ok=True)
    frame[COLS].to_csv(path, index=False)


def historical(tag):
    c = ft.Ctx()
    level = ft.level_candidates(c)
    if tag == "rehearsal2025":
        runs = Path(f"heat_ml/common/runs/s4_lag_{ft.MODE}")
        lo, hi = map(pd.Timestamp, ft.POOL40)
        level_origins = {w for w in c.weeks if lo <= w <= hi}
        emerging_origins = {c.weeks[o] for o in c.M.origins(ft.H)}
        assert (len(level_origins), len(emerging_origins)) == (40, 34)
    else:
        runs = Path("heat_ml/final/test2026/runs")
        level_origins = emerging_origins = set(ft.test_origins())
        assert len(level_origins) == 30
    root = SITE / "final_forecasts" / tag
    masked_cells = 0
    for origin in sorted(level_origins | emerging_origins):
        name = f"ridge_{origin.date()}.csv.gz"
        saved = pd.read_csv(runs / name, dtype={"unit":str})
        blend = saved[f"{ft.COND}|blend_aligned_level"]
        standalone = saved[f"{ft.COND}|standalone"]
        ridge = saved.assign(pred=blend.where(np.isfinite(blend), standalone))
        write(ridge, root/"ridge"/name, ft.H*len(c.units))
        if origin in level_origins:
            o = c.weeks.get_loc(origin)
            pred = level[o]["forecasts"]["v2_ly+gate"]
            assert np.isnan(pred).all(axis=1).tolist() == c.M.mask[o+1:o+ft.H+1].tolist()
            keys = pd.MultiIndex.from_product([range(1,ft.H+1), c.dongs], names=["h","unit"])
            values = pd.Series(pred.ravel(), index=keys, name="pred")
            frame = saved.loc[saved.unit.isin(c.dongs), COLS[:-1]].join(values,on=["h","unit"])
            masked_cells += int(frame.pred.isna().sum())
            write(frame,root/"v2_ly_gate"/name,ft.H*len(c.dongs),masked=True)
    print(tag, "ridge",len(level_origins|emerging_origins),"level",len(level_origins),"masked cells",masked_cells)


def live_level(c, origin, targets):
    # Historical calibrations keep their original release lag. The live
    # features can use the complete history now available through origin.
    M, LH = c.M, c.LH
    a = c.weeks.get_loc(origin)
    _, factor, _ = make(c.s4,M,LH)
    raw, adjusted, historical_mean, historical_lymean, actual = [], [], [], [], []
    for p in range(ft.LAG+12, a-ft.H+1):
        t = [i for i in range(p+1,p+ft.H+1) if not M.mask[i]]
        if not t:
            continue
        X,e = LH.at(p,ft.MODE)
        r = [c.ref(i) for i in t]
        f = factor(c.weeks.get_loc(last_known_week(c.weeks[p])))[0]
        raw.append(M.C[r])
        adjusted.append((M.C*f)[r])
        historical_mean.append(np.broadcast_to(np.nanmean(X[e-12:e+1], axis=0), M.C[r].shape))
        historical_lymean.append(np.broadcast_to(M.C[p-12-ft.LAG:p+1-ft.LAG].mean(0), M.C[r].shape))
        actual.append(M.W[t])

    def fit(lags, mean):
        D = (np.vstack(lags)-np.vstack(mean))/c.m23
        E = (np.vstack(actual)-np.vstack(historical_mean))/c.m23
        num, s = (D*E).sum(0), (D**2).sum(0)
        cg = num.sum()/s.sum()
        return cg+s/(s+ft.LAM*np.median(s))*(num/s-cg)

    m = M.C[a-12:a+1].mean(0)
    lym = M.C[a-12-ft.LAG:a+1-ft.LAG].mean(0)
    weeks = [pd.Timestamp(holiday_ref_week((w-timedelta(days=6)).date()))+timedelta(days=6) for w in targets]
    r = c.weeks.get_indexer(weeks)
    assert (r>=0).all() and (r<=a).all()
    raw_ly = M.C[r]
    baseline = m+fit(raw,historical_mean)*(raw_ly-m)
    shape = m*(raw_ly/lym)**np.clip(fit(raw,historical_lymean),0,1.5)
    adjusted_ly = (M.C*factor(a)[0])[r]
    v2 = m+fit(adjusted,historical_mean)*(adjusted_ly-m)
    lr = np.log(m/lym)
    gate = np.abs(lr-np.median(lr))>ft.XG
    return np.where(np.where(gate,shape,baseline)!=baseline,shape,v2)


def live():
    from heat_ml.festival import FestivalMixin, with_mixins
    from heat_ml.level import LevelMixin
    from heat_ml.semester import SemesterMixin
    from heat_ml.models import forecast
    from heat_ml.kr_calendar import HOLIDAYS
    import json

    origin = pd.Timestamp("2026-11-29")
    c = ft.Ctx()
    assert c.weeks[-1] == origin
    assert pd.to_datetime(["2027-01-01","2027-02-06","2027-02-07","2027-02-08","2027-02-09"]).isin(HOLIDAYS).all()
    panel = with_mixins(ft.S4Panel(),FestivalMixin,SemesterMixin,LevelMixin)
    panel.drop_pre_shift = False
    standalone, audit = forecast(panel,origin,"ridge",ft.CONDITION,1,staged=True)
    future = panel.examples([origin])
    assert panel.training(origin).week_end.max() == origin and future.y.isna().all()
    targets = pd.DatetimeIndex(sorted(future.week_end.unique()))
    assert targets.equals(pd.date_range("2026-12-06","2027-02-28",freq="W-SUN"))
    blend = (standalone + future.seasonal_aligned_level)/2
    root = SITE/"final_forecasts"/"next13"
    ridge = future.assign(pred=blend.where(np.isfinite(blend),standalone))
    write(ridge,root/"ridge_2026-11-29.csv.gz",ft.H*len(c.units))
    values = pd.Series(live_level(c,origin,targets).ravel(),index=pd.MultiIndex.from_product(
         [range(1,ft.H+1),c.dongs],names=["h","unit"]),name="pred")
    frame = future.loc[future.unit.isin(c.dongs),COLS[:-1]].join(values,on=["h","unit"])
    write(frame,root/"v2_ly_gate_2026-11-29.csv.gz",ft.H*len(c.dongs))
    (root/"audit.json").write_text(json.dumps(dict(origin=str(origin.date()), last_label=str(origin.date()),
        data_end=str(origin.date()), run_date=str(pd.Timestamp.now().date()), live_release_lag="none",
        level_historical_calibration=ft.MODE, ridge_training_rows=audit["training_rows"],
        ridge_params=audit["params"], calendar_patch="b78da17",ridge_units=len(c.units),
        level_units=len(c.dongs)),indent=2),encoding="utf-8")
    print("next13",len(ridge),len(frame),"training rows",audit["training_rows"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["aggregate", "rehearsal2025", "test2026", "next13"])
    parser.add_argument("--zips", type=Path)
    args = parser.parse_args()
    if args.stage == "aggregate":
        if args.zips is None:
            parser.error("aggregate requires --zips")
        aggregate(args.zips)
    elif args.stage == "next13":
        live()
    else:
        historical(args.stage)
