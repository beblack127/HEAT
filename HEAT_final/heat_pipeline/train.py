"""Train both selected models and save one reusable artifact per forecast origin."""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from .preprocess import check_end, read_weekly
from .settings import Settings
from .models import level, ridge


def train(settings, target, origins, output, alpha):
    check_end(read_weekly(target), settings.data_end)
    settings.initialize(target)
    from heat_dl.s4 import S4Panel
    from heat_ml.common.release_lag import check_calendar, lag_panel, last_known_week
    from heat_ml.festival import FestivalMixin, with_mixins
    from heat_ml.level import LevelMixin
    from heat_ml.semester import SemesterMixin

    if settings.mode == "test":
        check_calendar()
        ridge_panel = lag_panel(settings.release_mode)
        cutoff_for = last_known_week
    else:
        ridge_panel = with_mixins(S4Panel(), FestivalMixin, SemesterMixin, LevelMixin)
        ridge_panel.drop_pre_shift = False
        cutoff_for = pd.Timestamp

    history = level.LevelHistory(S4Panel(), settings)
    output.mkdir(parents=True, exist_ok=True)
    for origin in origins:
        cutoff = cutoff_for(origin)
        print(f"Training {origin.date()} with labels through {cutoff.date()}", flush=True)
        future = ridge_panel.examples([origin])
        if future.week_end.nunique() != settings.horizon or not future.week_end.gt(origin).all():
            raise ValueError("Unexpected forecast horizon.")
        artifact = {
            "version": 1,
            "mode": settings.mode,
            "origin": str(origin.date()),
            "data_end": str(settings.data_end.date()),
            "ridge": ridge.fit(ridge_panel, origin, cutoff, alpha),
            "level": history.fit(origin, cutoff),
            "future": future,
        }
        destination = output / f"heat_{origin.date()}.joblib"
        temporary = destination.with_suffix(".tmp")
        joblib.dump(artifact, temporary, compress=3)
        temporary.replace(destination)
        print(f"Saved {destination} (Ridge alpha={artifact['ridge']['alpha']})", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--input", type=Path, help="Override the packaged weekly CSV.")
    parser.add_argument("--origin", type=pd.Timestamp, help="Run one configured origin instead of the entire profile.")
    parser.add_argument("--alpha", type=float, help="Use a previously selected Ridge alpha.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    settings = Settings.load(args.config)
    if args.origin is not None and args.origin not in settings.origins:
        parser.error("--origin must be a Sunday in the configured range.")
    if args.alpha is not None and args.alpha <= 0:
        parser.error("--alpha must be positive.")
    origins = settings.origins if args.origin is None else [args.origin]
    train(settings, args.input or settings.target, origins, args.output, args.alpha)


if __name__ == "__main__":
    main()
