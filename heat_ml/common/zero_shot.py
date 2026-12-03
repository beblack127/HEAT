"""Zero-shot pretrained forecasters (config/dl_plan.yaml candidate 3, reference only; no training, no tuning).

Input per unit: the corrected weekly series as of the origin (panel.corrected(origin), the same input the other models
get), raw scale, from the first observed week. Interior missing weeks are filled by linear interpolation (TimesFM
needs complete series; Chronos gets the same filled series). No covariates. Output: the 0.5 quantile, 13 weeks,
clipped at 0. Units with fewer than 13 observed weeks fall back to seasonal_aligned_level (counted in the audit).
Checkpoints: amazon/chronos-bolt-base (chronos-forecasting), google/timesfm-2.5-200m-pytorch (timesfm).
"""

from functools import lru_cache

import numpy as np
import pandas as pd
import torch

from heat_ml.data import HORIZON

CHRONOS = "amazon/chronos-bolt-base"
TIMESFM = "google/timesfm-2.5-200m-pytorch"
MIN_WEEKS = 13


@lru_cache(maxsize=1)
def chronos():
    from chronos import BaseChronosPipeline
    return BaseChronosPipeline.from_pretrained(CHRONOS, device_map="cpu", torch_dtype=torch.float32)


@lru_cache(maxsize=1)
def timesfm_model():
    import timesfm
    m = timesfm.TimesFM_2p5_200M_torch.from_pretrained(TIMESFM)
    m.compile(timesfm.ForecastConfig(max_context=256, max_horizon=128, normalize_inputs=True,
                                     use_continuous_quantile_head=True, force_flip_invariance=True,
                                     infer_is_positive=True, fix_quantile_crossing=True))
    return m


def histories(panel, origin):
    values = panel.corrected(origin)
    values = values.loc[values.index <= origin]
    units, series = [], []
    for u in values.columns:
        s = values[u].astype("float64")
        s = s.loc[s.first_valid_index():] if s.first_valid_index() is not None else s.iloc[:0]
        s = s.interpolate(limit_area="inside").ffill()
        if s.notna().sum() >= MIN_WEEKS:
            units.append(str(u))
            series.append(s.to_numpy())
    return units, series


def to_future(future, units, pred, audit):
    from .dl_new import to_future as fill
    return fill(future, units, pred, audit)


def zs_chronos(panel, origin, future):
    units, series = histories(panel, origin)
    q, _ = chronos().predict_quantiles([torch.tensor(s, dtype=torch.float32) for s in series],
                                       prediction_length=HORIZON, quantile_levels=[0.5])
    pred = q[:, :, 0].numpy().astype("float64")
    return to_future(future, units, pred, {"checkpoint": CHRONOS, "units": len(units),
                                           "context_weeks": [int(min(map(len, series))), int(max(map(len, series)))]})


def zs_timesfm(panel, origin, future):
    units, series = histories(panel, origin)
    _, quantiles = timesfm_model().forecast(horizon=HORIZON, inputs=series)
    pred = np.asarray(quantiles)[:, :, 5].astype("float64")          # columns: mean, 0.1, ..., 0.9 -> 0.5
    return to_future(future, units, pred, {"checkpoint": TIMESFM, "units": len(units),
                                           "context_weeks": [int(min(map(len, series))), int(max(map(len, series)))]})
