"""Fit the final Ridge estimator and blend it with the aligned prior year."""

import numpy as np
from sklearn.linear_model import Ridge

CONDITION = "base_lag0_aligned+holiday+festival_sens+semester+semester_amp"


def fit(panel, origin, cutoff, alpha=None):
    from heat_ml.models import design, tune

    if alpha is None:
        params, _, _ = tune(panel, cutoff, "ridge", CONDITION, 1, staged=True)
    else:
        params = {"alpha": alpha}
    training = panel.training(origin)
    last_label = training.week_end.max()
    if last_label > cutoff:
        raise ValueError("Training used a label after the data cutoff.")
    matrix, preprocessor = design(training, None, CONDITION, "ridge", return_preprocessor=True)
    estimator = Ridge(**params, solver="lsqr").fit(matrix, np.log1p(training.y))
    return {
        "estimator": estimator,
        "preprocessor": preprocessor,
        "alpha": params["alpha"],
        "training_rows": len(training),
        "last_label": str(last_label.date()),
        "known_week": str(cutoff.date()),
    }


def predict(model, future):
    from heat_ml.models import restore

    matrix = model["preprocessor"].transform(future)
    standalone = restore(model["estimator"].predict(matrix))
    blend = (standalone + future.seasonal_aligned_level.to_numpy()) / 2
    return np.where(np.isfinite(blend), blend, standalone)
