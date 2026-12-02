"""Why a dong ranks high: feature-group contributions of 준혁 ridge (v2_final) to the emerging score.

Used by heat_ml.common.site_ridge for `parts` in the dong page JSON (data/processed/site, SCHEMA.md).

Method (one origin o, the page's scored weeks W):
1. Refit the ridge at o with the alpha the run already chose (runs/*/ridge_<o>.json), same design as
   heat_ml.models.design. The refit must reproduce the saved forecast (within 0.1%, lsqr tolerance); else it stops.
2. The ridge predicts z = log1p(y) as intercept + sum_j beta_j x_j + dong dummy. For each feature group g, take its part
   at o (forecast rows) minus its part at o - 52 weeks (the same horizons a year earlier). The intercept and the dong
   dummy cancel, so each group says how much the model's inputs moved against the same point last year.
3. Average over W with the forecast's weekly weights (y_hat_w / sum y_hat), then subtract the mean over the 424 dongs:
   the emerging score is a Seoul share, so only movement against the average dong counts.
4. The page score blends ridge and the aligned last year 1:1, so a ridge group enters with half its value, and the
   aligned-last-year half is one more driver (it is last year's weeks scaled by the 13-week year-on-year ratio).
5. base_effect: the ridge score compares the forecast with last year's actual weeks, and step 2 compares it with the
   model's own forecast a year earlier. The gap between the two (log share of the year-ago forecast - log share of
   the year-ago actual) is one more driver: positive when last year's weeks came in lower than the model expected.
   residual = score - (sum of drivers): the log-of-sum approximation and the blend's nonlinearity.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from heat_ml.models import (ABLATIONS, CONDITIONS, EXTRA_GROUPS, FEATURE_GROUPS, PHASE2_FEATURES,
                            PHASE2_REPLACED_GROUPS, restore)

YEAR = pd.Timedelta(weeks=52)

# group key -> (label shown on the page, features). Every ridge input must be in exactly one group.
GROUPS = {
    "recent_4w": ("최근 4주 흐름", ("lag0", "lag1", "lag2", "lag3", "lag4", "mean4")),
    "recent_13w": ("최근 13주 평균", ("lag13", "mean13")),
    "last_year": ("작년 이맘때 값", ("lag52_aligned", "target_lag52_aligned")),
    "season": ("계절 흐름", ("h", "sin1", "cos1", "sin2", "cos2", "sin3", "cos3")),
    "holiday": ("명절·공휴일", ("holiday_weekdays", "seollal_pre", "seollal_week", "seollal_post",
                            "chuseok_pre", "chuseok_week", "chuseok_post")),
    "festival": ("행사 민감도", ("festival_sens", "festival_sens_x_week")),
    "semester": ("학기", ("in_semester", "semester_start", "term_week",
                        "semester_amp", "semester_amp_x_term", "semester_amp_x_start")),
}
LY_HALF = ("ly_level_half", "작년 대비 13주 증가율")
BASE = ("base_effect", "작년 같은 기간 기저 효과")
DONG = "dong_level"                                      # cancels in step 2; kept to check that it does


def numeric_columns(condition):
    """The numeric ridge inputs, in heat_ml.models.design order."""
    base, *added = condition.split("+")
    groups = ABLATIONS.get(base, tuple(FEATURE_GROUPS))
    replaced = PHASE2_REPLACED_GROUPS.get(base, ())
    return ["h", *(name for group in groups if group not in replaced for name in FEATURE_GROUPS[group]),
            *PHASE2_FEATURES.get(base, ()), *CONDITIONS.get(base, ()),
            *(column for name in added for column in EXTRA_GROUPS.get(name, (name,)))]


def group_of(feature_name):
    kind, _, name = feature_name.partition("__")
    if kind == "unit":
        return DONG
    name = name.removeprefix("missingindicator_")
    for key, (_, members) in GROUPS.items():
        if name in members:
            return key
    raise KeyError(f"Ridge input {name} has no group in ridge_parts.GROUPS.")


def fit(panel, origin, condition, alpha):
    numeric = numeric_columns(condition)
    pre = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                                  StandardScaler()), numeric),
        ("unit", OneHotEncoder(handle_unknown="ignore"), ["unit"]),
    ])
    train = panel.training(origin)
    x = pre.fit_transform(train)
    ridge = Ridge(alpha=alpha, solver="lsqr").fit(x, np.log1p(train.y))
    return pre, ridge


def group_parts(pre, ridge, frame, units):
    """(h, unit, group) contributions beta_j x_j summed by group; rows of frame must cover h=1..13 x units."""
    x = pre.transform(frame)
    x = x.toarray() if hasattr(x, "toarray") else np.asarray(x)
    names = pre.get_feature_names_out()
    keys = [*GROUPS, DONG]
    gidx = np.array([keys.index(group_of(n)) for n in names])
    contrib = x * ridge.coef_
    out = np.zeros((len(frame), len(keys)))
    for k in range(len(keys)):
        out[:, k] = contrib[:, gidx == k].sum(1)
    index = pd.MultiIndex.from_arrays([frame.h.to_numpy(), frame.unit.astype(str).to_numpy()])
    table = pd.DataFrame(out, index=index, columns=keys)
    horizons = sorted(frame.h.unique())
    cube = np.stack([table.xs(h, level=0).reindex(units).to_numpy() for h in horizons])   # (h, unit, group)
    return cube, keys, x @ ridge.coef_ + ridge.intercept_, index


def ridge_parts(panel, origin, condition, alpha, units, dongs, scored_h, saved_standalone, n_base=None):
    """Per dong in `dongs`: {group: contribution to the ridge standalone score}, plus a refit check.

    units: panel unit order of saved_standalone's columns; saved_standalone: (13, len(units)) saved ridge forecast.
    scored_h: 0-based horizon rows of the scored weeks. n_base: the first n_base dongs set the average and the share
    denominator (default all); later ones (units added to 재민's 424) are measured on that same scale.
    Returns (DataFrame dongs x groups, check dict).
    """
    pre, ridge = fit(panel, origin, condition, alpha)
    now = panel.examples([origin])
    past = panel.examples([origin - YEAR])
    cube_now, keys, z_now, idx = group_parts(pre, ridge, now, units)
    cube_past, _, z_past, idx_past = group_parts(pre, ridge, past, units)

    # refit check: the same forecast as the saved run
    pred = pd.Series(restore(z_now), index=idx)
    refit = np.stack([pred.xs(h, level=0).reindex(units).to_numpy() for h in sorted(now.h.unique())])
    rel = np.nanmax(np.abs(refit - saved_standalone) / np.maximum(saved_standalone, 1))
    if not rel < 1e-3:                  # lsqr stops at a tolerance: refits agree to ~1e-5, not bit for bit
        raise ValueError(f"Refit at {origin.date()} does not reproduce the saved ridge forecast (max rel diff {rel:.2e}).")

    cols = [units.index(d) for d in dongs]
    w = saved_standalone[scored_h][:, cols]
    w = w / w.sum(0)                                                  # weekly weights per dong
    delta = (cube_now - cube_past)[scored_h][:, cols, :]              # (week, dong, group)
    per_dong = (delta * w[:, :, None]).sum(0)                         # (dong, group)
    nb = len(dongs) if n_base is None else n_base
    per_dong -= per_dong[:nb].mean(0)                                 # against the average of the 424 dongs
    table = pd.DataFrame(per_dong, index=dongs, columns=keys)
    past_pred = pd.Series(restore(z_past), index=idx_past)
    past_pred = np.stack([past_pred.xs(h, level=0).reindex(units).to_numpy() for h in sorted(past.h.unique())])
    s = past_pred[scored_h][:, cols].sum(0)
    table[BASE[0]] = np.log(s / s[:nb].sum())          # log share of the year-ago forecast; site_ridge subtracts the actual
    check = {"refit_max_rel_diff": float(rel), "alpha": alpha, "dong_level_max_abs": float(np.abs(table[DONG]).max())}
    return table.drop(columns=DONG), check


MIN_DRIVER = 0.01      # smaller parts are not shown as a reason (score sd is about 0.1)


def drivers(by_group, top=3):
    """Up to `top` drivers by size (at least MIN_DRIVER), with the page label and direction."""
    labels = {**{k: v[0] for k, v in GROUPS.items()}, LY_HALF[0]: LY_HALF[1], BASE[0]: BASE[1]}
    items = [kv for kv in sorted(by_group.items(), key=lambda kv: -abs(kv[1])) if abs(kv[1]) >= MIN_DRIVER][:top]
    return [{"key": k, "label": labels[k], "direction": "up" if v > 0 else "down", "value": round(v, 4)}
            for k, v in items]
