"""New models for the team common setting. Register a model here, run it with heat_ml.common.run_model, score it with
heat_ml.common.score_rule --model NAME.

A model is a function predict(panel, origin, future) -> (prediction, audit):
  panel   heat_ml panel for one input correction (S4 / none / legacy / daily_jan_did), with the festival, semester and
          level mixins (heat_ml.common.run_ridge.build_panel). panel.training(origin) holds every training row whose
          13-week target ended by the origin; use only that for fitting and tuning.
  origin  forecast origin (Sunday key). Data stop at 2025-08-31; no 2026 data.
  future  panel.examples([origin]) WITHOUT the target y (13 horizons x 426 units). Features in it are known at origin.
  prediction  array of weekly daily-mean visits (raw scale, >= 0), one per row of `future`, same order.
  audit   JSON-able dict (chosen hyperparameters etc.), saved next to the forecast.
Rules (CLAUDE.md, config/selection_rule.yaml): tune only inside the training window (e.g. the two 13-week blocks before
the origin, as heat_ml.models.tune); seed 42; never choose settings by looking at the 34 masked-origin scores.
Write the model list and search space in experiments/ before the first scored run.
"""

from heat_ml.models import forecast

RIDGE_CONDITION = "base_lag0_aligned+holiday+festival_sens+semester+semester_amp"


def ridge_v2_final(panel, origin, future):
    """준혁 ridge v2_final through this runner; must reproduce heat_ml/common/runs/<correction>/ridge_*.csv.gz."""
    pred, audit = forecast(panel, origin, "ridge", RIDGE_CONDITION, 1, staged=True)
    return pred, {"params": audit["params"], "training_rows": audit["training_rows"]}


def lightgbm_v2_final(panel, origin, future):
    """LightGBM on the ridge v2_final features (CLAUDE.md: run LightGBM with the same features as Ridge)."""
    pred, audit = forecast(panel, origin, "lightgbm", RIDGE_CONDITION, 4, staged=True)
    return pred, {"params": audit["params"], "iterations": audit["iterations"], "training_rows": audit["training_rows"]}


def last_year_aligned(panel, origin, future):
    """Holiday- and level-aligned same week last year (no fitting). A floor every model should beat."""
    return future.seasonal_aligned_level.to_numpy(), {}


def _lazy(module, name):
    """Import torch-based models only when they run (ridge and LightGBM runs do not need torch)."""
    def call(panel, origin, future):
        from importlib import import_module
        return getattr(import_module(f"heat_ml.common.{module}"), name)(panel, origin, future)
    call.__name__ = name
    return call


MODELS = {
    "ridge_v2_final": ridge_v2_final,
    "lightgbm_v2_final": lightgbm_v2_final,
    "last_year_aligned": last_year_aligned,
    # config/dl_plan.yaml
    **{name: _lazy("dl_new", name) for name in ("dl_xrank", "dl_xrank_l0", "dl_graph", "dl_graph_placebo", "dl_gru_c")},
    **{name: _lazy("zero_shot", name) for name in ("zs_chronos", "zs_timesfm")},
}
