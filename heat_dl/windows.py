"""Turn a heat_ml Panel into direct 13-week windows for the DL models.

One sample = (dong, origin s). Everything is scaled by the dong's mean over the 13 weeks ending at s:
  hist   (L, C_h)  log(y / scale) for the L weeks ending at s, plus per-week calendar and anomaly flags
  fut    (13, C_f) prior-year anchor log(y[s+h-52] / scale) with an availability mask, calendar of the
                   target week and of the anchor week
  static (S,)      log scale (standardised later; dropped with log_scale=False), the anchor-available share,
                   and with base_step=True the 기저 단계 (재민 reports/boost) with an availability flag:
                   log share(4 weeks ending at s-52) - log share(13 target weeks s+1-52..s+13-52), both a year
                   earlier and so known at s. Shares are over all units of the same as-of-cutoff frame.
  target (13,)     y[s+h] / scale (training labels only)
Inputs and labels for a cutoff c come from panel.corrected(c), so nothing after c is used.
"""

import numpy as np
import pandas as pd

from heat_ml.data import HORIZON, WEEK
from heat_ml.features import fourier
from heat_ml.kr_calendar import WINDOWS, week_calendar

H = HORIZON
LAG = 52


def calendar_matrix(weeks):
    cal = week_calendar(weeks)
    frame = pd.DataFrame({
        "holiday": cal.holiday_days / 7, "seollal": cal.seollal_days.gt(0), "chuseok": cal.chuseok_days.gt(0),
        "semester": cal.semester_start,
        "anomaly": cal[[f"{name}_days" for name in WINDOWS]].sum(axis=1).gt(0),
    }, index=weeks).astype("float32")
    for name, values in fourier(weeks).items():
        frame[name] = np.asarray(values, dtype="float32")
    return frame


class Windows:
    def __init__(self, panel, history=26, base_step=False, log_scale=True):
        self.base_step = base_step
        self.log_scale = log_scale
        self.static_names = (["log_scale"] if log_scale else []) + ["anchor_share"] + \
            (["base_step", "base_step_ok"] if base_step else [])
        self.standardize = [k for k, n in enumerate(self.static_names) if n == "log_scale"]
        self.panel = panel
        self.L = history
        self.weeks = panel.weeks
        self.units = panel.units
        self.cal = calendar_matrix(self.weeks).to_numpy()
        self.hist_cal = [0, 1, 2, 4]          # holiday, seollal, chuseok, anomaly
        self.fut_cal = list(range(self.cal.shape[1]))
        self.anchor_cal = [0, 1, 2, 4]

    def index(self, week):
        return int(self.weeks.get_loc(week))

    def build(self, values, origins, labels=None):
        """values: corrected weekly frame as of the cutoff (weeks × units). Returns a dict of arrays."""
        Y = values.reindex(self.weeks).to_numpy(dtype="float64")
        Z = None if labels is None else labels.reindex(self.weeks).to_numpy(dtype="float64")
        U = len(self.units)
        out = {k: [] for k in ("hist", "fut", "static", "target", "scale", "unit", "origin", "clean")}
        for s in origins:
            i = self.index(s)
            if i - self.L + 1 < 0 or i - 12 < 0:
                continue
            scale = np.nanmean(Y[i - 12:i + 1], axis=0)
            ok = np.isfinite(scale) & (scale > 0)
            hist = np.log(np.clip(Y[i - self.L + 1:i + 1], 1e-6, None) / scale)            # L × U
            hist = np.where(np.isfinite(hist), hist, 0.0)
            hcal = np.repeat(self.cal[i - self.L + 1:i + 1][:, None, self.hist_cal], U, axis=1)
            t = np.arange(i + 1, i + 1 + H)
            a = t - LAG
            anchor = np.full((H, U), np.nan)
            ok_a = a >= 0
            anchor[ok_a] = Y[a[ok_a]]
            mask = np.isfinite(anchor) & (anchor > 0)
            alog = np.where(mask, np.log(np.where(mask, anchor, 1.0) / scale), 0.0)
            tcal = np.repeat(self.cal[t][:, None, self.fut_cal], U, axis=1)
            acal = np.zeros((H, U, len(self.anchor_cal)))
            acal[ok_a] = np.repeat(self.cal[a[ok_a]][:, None, self.anchor_cal], U, axis=1)
            fut = np.concatenate([alog[..., None], mask[..., None], tcal, acal], axis=2)      # H × U × C_f
            if Z is not None:
                if t[-1] >= len(self.weeks):
                    continue
                target = Z[t] / scale                                                       # H × U
                ok = ok & np.isfinite(target).all(axis=0)
            else:
                target = np.full((H, U), np.nan)
            hist_x = np.concatenate([hist[..., None], hcal], axis=2)                        # L × U × C_h
            out["hist"].append(hist_x.transpose(1, 0, 2)[ok])
            out["fut"].append(fut.transpose(1, 0, 2)[ok])
            static = ([np.log(scale)] if self.log_scale else []) + [mask.mean(axis=0)]
            if self.base_step:
                step, avail = self.base_step_at(Y, i)
                static += [step, avail]
            out["static"].append(np.stack(static, axis=1)[ok])
            out["target"].append(target.T[ok])
            out["scale"].append(scale[ok])
            out["unit"].append(np.arange(U)[ok])
            out["origin"].append(np.full(ok.sum(), s, dtype="datetime64[ns]"))
            # 1 where the target week has no day inside a listed anomaly window
            out["clean"].append(np.repeat(1 - self.cal[t][None, :, 4], ok.sum(), axis=0))
        return {k: np.concatenate(v) for k, v in out.items()}

    @staticmethod
    def log_share(Y, rows):
        s = np.nansum(Y[rows], axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log(s / s.sum())

    def base_step_at(self, Y, i):
        """기저 단계 at origin index i (13-week target window), 0 with flag 0 when the year-earlier weeks are missing."""
        U = Y.shape[1]
        if i - 3 - LAG < 0:
            return np.zeros(U), np.zeros(U)
        step = self.log_share(Y, list(range(i - 3 - LAG, i + 1 - LAG))) - \
            self.log_share(Y, list(range(i + 1 - LAG, i + 1 + H - LAG)))
        avail = np.isfinite(step)
        return np.where(avail, step, 0.0), avail.astype(float)

    def training_origins(self, cutoff, first_label_end=None):
        """Origins whose 13 label weeks end on or before cutoff (and at or after first_label_end)."""
        last = cutoff - H * WEEK
        origins = self.weeks[(self.weeks <= last) & (self.weeks >= self.weeks[self.L - 1])]
        return origins
