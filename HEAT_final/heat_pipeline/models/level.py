"""Calibrate and apply the final v2_ly+gate estimator."""

from functools import lru_cache

import numpy as np
import pandas as pd


class LevelHistory:
    def __init__(self, panel, settings):
        from heat_dl.s4 import LAG, Masked
        from heat_ml.common.release_lag import last_known_week
        from heat_ml.common.score_lag import LagHistory
        from src.gt_refine.panel import holiday_ref_week

        self.settings = settings
        self.panel = panel
        self.lag = LAG
        self.masked = Masked(panel)
        self.history = LagHistory(self.masked)
        self.weeks = self.masked.weeks
        self.known_week = last_known_week
        self.holiday_ref = holiday_ref_week
        self.scale = self.masked.W[self.weeks.year == 2023].mean(0)

    def prior_indices(self, dates):
        mondays = dates - pd.Timedelta(days=6)
        sundays = [pd.Timestamp(self.holiday_ref(monday.date())) + pd.Timedelta(days=6) for monday in mondays]
        indices = self.weeks.get_indexer(sundays)
        if (indices < 0).any():
            raise ValueError("Holiday-aligned observations are missing from the input.")
        return indices

    @lru_cache(maxsize=None)
    def adjustment(self, index):
        from heat_ml.level import detect_shifts

        end = self.weeks[index]
        changes = detect_shifts(self.panel.s4.loc[:end], end).reindex(self.masked.dongs)
        factors = np.ones_like(self.masked.C)
        for column in np.flatnonzero(changes.shift_week.notna().to_numpy()):
            factors[self.weeks < changes.shift_week.iloc[column], column] = np.exp(changes.shift_size.iloc[column])
        return factors

    @lru_cache(maxsize=None)
    def history_row(self, index):
        masked = self.masked
        target = np.arange(index + 1, index + 1 + self.settings.horizon)
        target = target[~masked.mask[target]]
        if not len(target):
            return None
        visible, end = self.history.at(index, self.settings.release_mode)
        known = self.weeks.get_loc(self.known_week(self.weeks[index]))
        ref = self.prior_indices(self.weeks[target])
        return (
            np.nanmean(visible[end - 12:end + 1], axis=0),
            masked.C[index - 12 - self.lag:index + 1 - self.lag].mean(0),
            masked.C[ref],
            (masked.C * self.adjustment(known))[ref],
            masked.W[target],
        )

    def fit(self, origin, cutoff):
        end = self.weeks.get_loc(cutoff)
        rows = [self.history_row(index) for index in range(self.lag + 12, end - self.settings.horizon + 1)]
        rows = [row for row in rows if row is not None]
        if not rows:
            raise ValueError("Insufficient complete calibration windows.")
        errors = np.vstack([(observed - mean) / self.scale for mean, _, _, _, observed in rows])

        def weights(col, baseline):
            differences = np.vstack([(row[col] - row[baseline]) / self.scale for row in rows])
            numerator = (differences * errors).sum(0)
            squared = (differences ** 2).sum(0)
            pooled = numerator.sum() / squared.sum()
            shrinkage = squared / (squared + self.settings.level_lambda * np.median(squared))
            return pooled + shrinkage * (numerator / squared - pooled)

        index = self.weeks.get_loc(origin)
        target = pd.date_range(origin + pd.Timedelta(weeks=1), periods=self.settings.horizon, freq="W-SUN")
        ref = self.prior_indices(target)
        if (ref > end).any():
            raise ValueError("Forecast references exceed the known data cutoff.")
        visible, recent_end = self.history.at(index, self.settings.release_mode if self.settings.mode == "test" else "none")
        excluded = self.masked.mask[self.weeks.get_indexer(target)] if self.settings.mode == "test" else np.zeros(len(target), bool)
        return {
            "weights": weights(2, 0), "shape_weights": weights(2, 1), "adjusted_weights": weights(3, 0),
            "recent_mean": np.nanmean(visible[recent_end - 12:recent_end + 1], axis=0),
            "prior_mean": self.masked.C[index - 12 - self.lag:index + 1 - self.lag].mean(0),
            "prior": self.masked.C[ref], "adjusted": (self.masked.C * self.adjustment(end))[ref],
            "units": list(self.masked.dongs), "dates": target, "excluded": excluded,
            "gate_threshold": self.settings.gate_threshold,
        }


def predict(model):
    mean, prior, prior_mean = model["recent_mean"], model["prior"], model["prior_mean"]
    baseline = mean + model["weights"] * (prior - mean)
    shape = mean * (prior / prior_mean) ** np.clip(model["shape_weights"], 0, 1.5)
    adjusted = mean + model["adjusted_weights"] * (model["adjusted"] - mean)
    ratio = np.log(mean / prior_mean)
    gate = np.abs(ratio - np.median(ratio)) > model["gate_threshold"]
    result = np.where(np.where(gate, shape, baseline) != baseline, shape, adjusted)
    result[model["excluded"]] = np.nan
    return result
