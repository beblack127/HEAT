"""Export both models' weekly forecasts from locally trained artifacts."""

import argparse
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

from .models import level, ridge
from .settings import ENGINE

COLUMNS = ["origin", "unit", "week_end", "h", "y", "pred"]


def write(frame, path, *, masked=False):
    if frame.duplicated(["origin", "unit", "week_end"]).any():
        raise ValueError("Duplicate forecast keys.")
    if not np.isfinite(frame.pred.dropna()).all() or (not masked and frame.pred.isna().any()):
        raise ValueError("Unexpected missing or non-finite forecasts.")
    temporary = path.with_suffix(".tmp.gz")
    frame[COLUMNS].to_csv(temporary, index=False, compression="gzip")
    temporary.replace(path)


def predict(artifact_path, output):
    # The artifact uses sklearn and pandas objects. Load only locally generated files.
    sys.path.insert(0, str(ENGINE))
    artifact = joblib.load(artifact_path)
    if artifact["version"] != 1:
        raise ValueError("Unsupported model artifact version.")
    origin, mode = artifact["origin"], artifact["mode"]
    future = artifact["future"]
    ridge_model, level_model = artifact["ridge"], artifact["level"]
    ridge_frame = future.assign(pred=ridge.predict(ridge_model, future))
    keys = pd.MultiIndex.from_product([level_model["dates"], level_model["units"]], names=["week_end", "unit"])
    values = pd.Series(level.predict(level_model).ravel(), index=keys, name="pred")
    level_frame = future.loc[future.unit.isin(level_model["units"])].join(values, on=["week_end", "unit"], validate="one_to_one")
    if len(level_frame) != len(keys):
        raise ValueError("Forecast domains differ between the fitted models.")
    output.mkdir(parents=True, exist_ok=True)
    write(ridge_frame, output / f"ridge_{origin}.csv.gz")
    write(level_frame, output / f"v2_ly_gate_{origin}.csv.gz", masked=mode == "test")
    audit = {key: artifact[key] for key in ("mode", "origin", "data_end")}
    audit.update({key: ridge_model[key] for key in ("alpha", "training_rows", "known_week", "last_label")})
    audit["ridge_units"] = int(ridge_frame.unit.nunique())
    audit["level_units"] = len(level_model["units"])
    (output / f"audit_{origin}.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"{origin} · {len(ridge_frame):,} Ridge rows · {len(level_frame):,} level rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True, help="A locally generated artifact or a directory of artifacts.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    artifacts = sorted(args.models.glob("heat_*.joblib")) if args.models.is_dir() else [args.models]
    if not artifacts:
        parser.error("No trained HEAT artifacts found.")
    for artifact in artifacts:
        predict(artifact, args.output)


if __name__ == "__main__":
    main()
