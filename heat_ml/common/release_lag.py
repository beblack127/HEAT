"""Release lag for the team common setting (config/release_lag_plan.yaml, asked by 재현 on 2026-12-04).

Living mobility is published around the 10th of the next month (재현 release_calendar.csv, conservative). At an
origin p the last known week is a(p); weeks a(p)+1..p are not known yet. This module applies one rule everywhere:
  - inputs at any origin p (forecast, training, tuning): S4 history <= a(p), gap weeks per mode
  - labels of a model fit at c: only weeks <= a(c)
  - tuning blocks end at a(c) (forecast_lag)
Modes:
  fill_lastyear  gap week w = S4[w-52] x sum S4[a-3..a] / sum S4[a-55..a-52]           (MAIN, 경호 method)
  fill_avg       (lastyear + subway) / 2, subway = alight(w) x sum S4[a-3..a] / sum alight[a-3..a]; the origin's own
                 week uses Mon-Thu alighting (published 3 days later). No station: lastyear. (재현 fill.py)
                 Either fill falls back to lastyear, then to the last-4-week mean, when a value is missing or <= 0.
  shift          no filling: features from a(p); forecast weeks p+1..p+13 at distance h = w - a(p) (up to 19)
Subway rows after 2025-08-31 are dropped on load (no 2026 data before the final test).
"""

import calendar as _cal
from datetime import timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

import heat_ml.features as F
from heat_dl.s4 import DATA_END
from heat_ml.models import design, fit_predict, tune

ROOT = Path(__file__).resolve().parents[2]
CALENDAR = ROOT / "data/processed/gapfill/release_calendar.csv"
SUBWAY = ROOT / "data/processed/gapfill/subway_weekly.csv.gz"
WEEK = timedelta(weeks=1)
RELEASE_DAY = 10
MODES = ("fill_lastyear", "fill_avg", "shift")


def last_known_week(origin):
    """Last Sunday whose 7 days are in a month published (on the 10th of the next month) by the origin."""
    origin = pd.Timestamp(origin)
    y, m = origin.year, origin.month
    if origin.day < RELEASE_DAY:                     # this month's release has not happened: last full month is m-2
        m -= 1
    m -= 1
    while m < 1:
        y, m = y - 1, m + 12
    last_day = pd.Timestamp(y, m, _cal.monthrange(y, m)[1])
    return last_day - timedelta(days=(last_day.weekday() + 1) % 7)   # Sunday on or before last_day


def check_calendar():
    """last_known_week must reproduce 재현's release_calendar.csv for every listed origin."""
    cal = pd.read_csv(CALENDAR, parse_dates=["origin", "mobility_last_week"])
    bad = [o for o, a in zip(cal.origin, cal.mobility_last_week) if last_known_week(o) != a]
    if bad:
        raise ValueError(f"release rule differs from release_calendar.csv at {len(bad)} origins, e.g. {bad[:3]}")
    return len(cal)


def lastyear_fill(C, a, weeks):
    """C: DataFrame weeks x units (known values <= a). Returns {week: Series}."""
    rec = C.loc[a - 3 * WEEK:a].sum()
    ly4 = C.reindex([a - (52 + k) * WEEK for k in range(3, -1, -1)]).sum(min_count=4)
    out = {}
    for w in weeks:
        ly = C.reindex([w - 52 * WEEK]).iloc[0] * rec / ly4
        fallback = rec / 4
        out[w] = ly.where(np.isfinite(ly) & (ly > 0), fallback)
    return out


def load_subway(weeks, units):
    s = pd.read_csv(SUBWAY, dtype={"unit": str}, parse_dates=["week_end"])
    s = s.loc[s.week_end.le(DATA_END)]                                # no 2026 data before the final test
    s7 = s.pivot(index="week_end", columns="unit", values="alight_7d").reindex(index=weeks, columns=units)
    smt = s.pivot(index="week_end", columns="unit", values="alight_mt").reindex(index=weeks, columns=units)
    return s7, smt


def gap_fill(known, a, p, mode, s7=None, smt=None):
    """Gap weeks a+1..p for a fill mode. known: DataFrame weeks x units with values only through a."""
    weeks = list(pd.date_range(a + WEEK, p, freq="W-SUN"))
    ly = lastyear_fill(known, a, weeks)
    if mode == "fill_lastyear":
        return ly
    rec = known.loc[a - 3 * WEEK:a].sum()
    out = {}
    for w in weeks:
        S = smt if w == p else s7
        sw = S.loc[w] * rec / S.loc[a - 3 * WEEK:a].sum(min_count=4)
        avg = (ly[w] + sw) / 2
        out[w] = avg.where(np.isfinite(avg) & (avg > 0), ly[w])
    return out


class LagMixin:
    """Put between the feature mixins and the base panel: with_lag(panel, mode) does it."""

    lag_mode = "fill_lastyear"

    def _lag_init(self, mode):
        if mode not in MODES:
            raise ValueError(mode)
        self.lag_mode, self._label_cut, self._shift_raw = mode, None, None
        self._lag_cache = {}
        self._s7 = self._smt = None
        if mode == "fill_avg":
            self._s7, self._smt = load_subway(self.weeks, self.units)

    def corrected(self, cutoff):
        cutoff = pd.Timestamp(cutoff)
        if self._shift_raw is not None and cutoff == self._shift_raw:      # shift mode: history at a(p) as published
            return super().corrected(cutoff)
        a = last_known_week(cutoff)
        if self._label_cut is not None and cutoff == self._label_cut:     # labels of a fit at c: weeks <= a(c)
            return super().corrected(min(a, cutoff))
        if a >= cutoff:
            return super().corrected(cutoff)
        key = (cutoff, self.lag_mode)
        if key not in self._lag_cache:
            base = super().corrected(cutoff)
            known = base.loc[:a]
            hist = base.copy()
            hist.loc[a + WEEK:cutoff] = np.nan               # shift: unknown weeks stay missing
            if self.lag_mode != "shift":
                if len(known) >= 4:
                    for w, v in gap_fill(known, a, cutoff, self.lag_mode, self._s7, self._smt).items():
                        hist.loc[w] = v.reindex(hist.columns).to_numpy()
            self._lag_cache[key] = hist
        return self._lag_cache[key].copy()

    def examples(self, origins, label_cutoff=None):
        frames = []
        for p in origins:
            p = pd.Timestamp(p)
            prev = self._label_cut
            self._label_cut = label_cutoff
            try:
                a = last_known_week(p)
                if self.lag_mode != "shift" or a >= p:
                    frames.append(super().examples([p], label_cutoff))
                    continue
                gap = int((p - a) / WEEK)
                saved = F.HORIZON
                F.HORIZON, self._shift_raw = saved + gap, a
                try:
                    frame = super().examples([a], label_cutoff)
                finally:
                    F.HORIZON, self._shift_raw = saved, None
                frame = frame.loc[frame.week_end > p].copy()
                frame["origin"] = p
                frames.append(frame)
            finally:
                self._label_cut = prev
        return pd.concat(frames, ignore_index=True)


class ShiftLevelMixin:
    """Shift mode only, on top of LevelMixin: its level columns need 13 full weeks before the origin, which the
    unknown weeks break. Recompute them at the info end a(p), as every other shift-mode input is."""

    def examples(self, origins, label_cutoff=None):
        frame = super().examples(origins, label_cutoff)
        if self.lag_mode != "shift" or frame.empty:
            return frame
        from heat_ml.level import SHIFT_CAP, counterpart, detect_shifts, level_ratio
        stacked = self.s4.stack(future_stack=True)
        for p in frame.origin.unique():
            p = pd.Timestamp(p)
            a = last_known_week(p)
            if a >= p:
                continue
            rows = frame.origin.eq(p).to_numpy()
            sub = frame.loc[rows]
            known = self.s4.loc[:a]
            ratio = level_ratio(known, a).reindex(sub.unit).to_numpy()
            pairs = pd.MultiIndex.from_arrays([sub.week_end.map({w: counterpart(w) for w in sub.week_end.unique()}), sub.unit])
            aligned = stacked.reindex(pairs).to_numpy()
            found = detect_shifts(known, a).reindex(sub.unit)
            frame.loc[rows, "level_ratio"] = ratio
            frame.loc[rows, "target_lag52_level"] = sub.target_lag52.to_numpy() + ratio
            frame.loc[rows, "seasonal_level"] = sub.seasonal.to_numpy() * np.exp(ratio)
            frame.loc[rows, "target_lag52_aligned_level"] = np.log1p(aligned) + ratio
            frame.loc[rows, "seasonal_aligned_level"] = aligned * np.exp(ratio)
            frame.loc[rows, "weeks_since_shift"] = ((p - found.shift_week) / WEEK).clip(upper=SHIFT_CAP).fillna(SHIFT_CAP).to_numpy()
            frame.loc[rows, "shift_size"] = found.shift_size.to_numpy()
        return frame


def lag_panel(mode):
    """S4 panel with the v2_final feature mixins and LagMixin right above S4Panel (below the feature mixins)."""
    from heat_dl.s4 import S4Panel
    from heat_ml.festival import FestivalMixin, with_mixins
    from heat_ml.level import LevelMixin
    from heat_ml.semester import SemesterMixin
    panel = with_mixins(S4Panel(), ShiftLevelMixin, FestivalMixin, SemesterMixin, LevelMixin, LagMixin)
    panel.drop_pre_shift = False
    panel._lag_init(mode)
    return panel


def forecast_lag(panel, origin, condition):
    """heat_ml.models.forecast for ridge, with the tuning blocks ending at a(origin) (labels known at the origin)."""
    a = last_known_week(origin)
    params, steps, audit = tune(panel, a, "ridge", condition, 1, staged=True)
    train = panel.training(origin)
    if train.week_end.max() > a:
        raise AssertionError("training label after the last published week")
    future = panel.examples([origin])
    x, vx = design(train, future, condition, "ridge")
    pred, _ = fit_predict("ridge", params, x, train.y, vx, 1, steps)
    return pred, future, {"params": params, "training_rows": len(train), "last_label": str(train.week_end.max().date()),
                          "known_week": str(a.date())}
