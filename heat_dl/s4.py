"""Team common setting (2026-11-30): S4-corrected input, raw truth, 재민's masked scoring.

- S4Panel: history (what the model sees as of an origin) = S4-corrected `y` from
  data/processed/mobility/target_2023_2025_s4.csv; truth (`raw`) = `y_raw`. Use with --correction none,
  so nothing is corrected twice. Weeks after DATA_END (2025-08-31) are dropped: no 2025-09+ and no 2026 data.
- Masked scoring follows 재민's src/masked/run_masked_eval.py exactly, translated from his Monday week keys to
  heat_ml's Sunday keys (same Monday–Sunday weeks, key + 6 days):
    mask[t]  = week t touches an anomaly window (panel.ANOMALIES)
    ok[t]    = not mask[t] and not mask[t - 52]
    truth(o, h): S = [t in o+1..o+h if ok[t]], scored only if |S| >= ceil(h/2);
                 g = log share(raw, S) - log share(raw, S - 52), shares over 재민's 424 dongs, then size floor.
  Origins: o in 64.. with o + h <= index of DATA_END and truth scored (13 weeks: 34 origins, 4: 43, 8: 44).
"""

import math
import os
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from heat_ml.data import START, load_target
from heat_ml.features import Panel

ROOT = Path(__file__).resolve().parents[1]
# The final 2026 test (config/final_test_2026.yaml) sets HEAT_S4_TARGET / HEAT_DATA_END; nothing else does, so every
# earlier result keeps the 2025-08-31 end.
S4_TARGET = Path(os.environ.get("HEAT_S4_TARGET", ROOT / "data/processed/mobility/target_2023_2025_s4.csv"))
TRANSFERS = ROOT / "data/processed/transfers/transfers.csv"
COMMON_416 = ROOT / "reports/gt_midterm/tables/t11_search_by_dong.csv"
DATA_END = pd.Timestamp(os.environ.get("HEAT_DATA_END", "2025-08-31"))   # Sunday of 재민's DATA_END week (Monday 2025-08-25)
LAG = 52
O_MIN = 12 + LAG
# 재민 panel.ANOMALIES (Monday keys) -> Sunday keys
ANOMALIES = {"2024-08~10": ("2024-08-04", "2024-11-03"), "2025-01": ("2025-01-05", "2025-01-26"),
             "2025-03~04": ("2025-03-02", "2025-05-04")}
# Units 재민's panel.load_daily drops (code changes mid-period, merge=False): his emerging set has 424 dongs.
JAEMIN_DROPPED = ("11230536", "11680675")


class S4Panel(Panel):
    """raw = y_raw (truth), corrected(c) = S4 y through c. full_window_means as in heat_ml v2."""
    full_window_means = True

    def __init__(self, path=S4_TARGET, end=DATA_END):
        frame = pd.read_csv(path, dtype={"unit": str})
        if "y_raw" not in frame:
            raise ValueError("S4Panel needs the S4 table with y_raw.")
        frame["week_end"] = pd.to_datetime(frame.week_end)
        frame = frame.loc[frame.week_end.le(end)]
        raw = load_target_frame(frame.assign(y=frame.y_raw, seoul_y=frame.seoul_y_raw))
        cor = load_target_frame(frame)
        super().__init__(raw, {})
        self.s4 = cor.pivot(index="week_end", columns="unit", values="y").reindex(self.weeks)[self.units]
        self.end = end

    def factor(self, cutoff):
        return "S4 table (precomputed, whole-window factors)"

    def corrected(self, cutoff):
        return self.s4.loc[:cutoff].copy()


def load_target_frame(frame):
    """heat_ml.data.load_target on an in-memory frame (n_days < 4 -> missing, weeks from START)."""
    frame = frame[["unit", "week_end", "y", "n_days", "seoul_y"]].copy()
    frame.loc[frame.n_days.lt(4), "y"] = np.nan
    return frame.loc[frame.week_end.ge(START)]


def make_panel(correction, target):
    """--correction none with the S4 table -> S4Panel. Anything else on the S4 table would correct twice."""
    head = pd.read_csv(target, nrows=1)
    if "y_raw" in head:
        if correction != "none":
            raise ValueError("The S4 table is already corrected: use --correction none.")
        return S4Panel(target)
    from heat_ml.correction import make_panel as heat_ml_panel
    return heat_ml_panel(correction, load_target(target))


def common_416():
    return pd.read_csv(COMMON_416, dtype={"unit": str}).unit.tolist()


class Masked:
    """재민's masked truth and baselines on the panel's Sunday calendar."""

    def __init__(self, panel):
        self.panel = panel
        self.weeks = panel.weeks[panel.weeks <= panel.end]
        self.n = len(self.weeks)
        self.i_end = int(self.weeks.get_loc(panel.end))
        self.dongs = [u for u in panel.units if u not in JAEMIN_DROPPED]
        self.W = panel.raw.loc[self.weeks, self.dongs].to_numpy(dtype="float64")
        self.C = panel.s4.loc[self.weeks, self.dongs].to_numpy(dtype="float64")
        if np.isnan(self.W).any():
            raise ValueError("재민's dong set must be complete through DATA_END.")
        y23 = self.W[[i for i, w in enumerate(self.weeks) if w.year == 2023]].mean(axis=0)
        self.keep = y23 >= np.quantile(y23, 0.25)
        self.kdongs = np.array(self.dongs)[self.keep]
        self.mask = np.array([any(pd.Timestamp(a) <= w <= pd.Timestamp(b) for a, b in ANOMALIES.values())
                              for w in self.weeks])
        self.ok = np.array([not self.mask[t] and (t < LAG or not self.mask[t - LAG]) for t in range(self.n)])
        t = pd.read_csv(TRANSFERS, dtype={"dong_up": str, "dong_down": str})
        t = t.loc[t.clear.eq(1)]
        self.transfers = [(pd.Timestamp(w) + timedelta(days=6), u, d) for w, u, d in zip(t.week, t.dong_up, t.dong_down)]

    @staticmethod
    def lsh(X, rows):
        s = X[rows].sum(0)
        return np.log(s / s.sum())

    def scored_weeks(self, o, h):
        return [t for t in range(o + 1, o + h + 1) if self.ok[t]]

    def truth(self, o, h):
        S = self.scored_weeks(o, h)
        if len(S) < math.ceil(h / 2):
            return None, len(S)
        return (self.lsh(self.W, S) - self.lsh(self.W, [t - LAG for t in S]))[self.keep], len(S)

    def origins(self, h):
        return [o for o in range(O_MIN, self.n - h) if o + h <= self.i_end and self.truth(o, h)[0] is not None]

    def baselines(self, o, h):
        """재민 feats(): momentum, change_4w, blend (= change_4w + 0.25 x base step) from the S4 input."""
        C, r = self.C, (lambda a, b: list(range(a, b + 1)))
        lB = self.lsh(C, r(o + 1 - LAG, o + h - LAG))
        yo4, ly4 = self.lsh(C, r(o - 3, o)) - self.lsh(C, r(o - 3 - LAG, o - LAG)), self.lsh(C, r(o - 3 - LAG, o - LAG))
        yo13 = self.lsh(C, r(o - 12, o)) - self.lsh(C, r(o - 12 - LAG, o - LAG))
        return {"momentum(13주 변화)": yo13[self.keep], "change_4w(최근 4주 변화)": yo4[self.keep],
                "blend(4주 변화+0.25×기저 단계)": (yo4 + 0.25 * (ly4 - lB))[self.keep]}

    def predicted_change(self, o, h, pred):
        """pred: (13 × dongs) forecasts for weeks o+1..o+13 in 재민's dong order. Same masked weeks as truth;
        the year-earlier weeks are clean, so raw = S4 there."""
        S = self.scored_weeks(o, h)
        P = pred[[t - o - 1 for t in S]]
        s = P.sum(0)
        return (np.log(s / s.sum()) - self.lsh(self.W, [t - LAG for t in S]))[self.keep]

    def transfer_affected(self, o, h):
        """재민 panel.transfer_affected: transfer week in weeks o-LAG-12 .. o+h."""
        lo, hi = self.weeks[max(0, o - LAG - 12)], self.weeks[min(self.n - 1, o + h)]
        return {c for w, up, dn in self.transfers if lo <= w <= hi for c in (up, dn)}


def rank(v):
    return pd.Series(v).rank(method="average").to_numpy()


def spearman(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(rank(a[m]), rank(b[m]))[0, 1])


def topk(v, q=0.10):
    k = int(round(len(v) * q))
    return set(np.argsort(-v, kind="stable")[:k])
