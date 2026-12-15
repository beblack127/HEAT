"""Load one forecast profile and initialize its original algorithms."""

from dataclasses import dataclass
import os
from pathlib import Path
import sys

import pandas as pd
import yaml

ENGINE = Path(__file__).resolve().parent / "_engine"


@dataclass(frozen=True)
class Settings:
    mode: str
    target: Path
    reference_dir: Path
    data_end: pd.Timestamp
    origins: pd.DatetimeIndex
    horizon: int
    release_mode: str
    level_lambda: float
    gate_threshold: float

    @classmethod
    def load(cls, path):
        path = Path(path).resolve()
        profile = yaml.safe_load(path.read_text(encoding="utf-8"))
        root = path.parent.parent
        for key in ("target", "reference_dir"):
            profile[key] = (root / profile[key]).resolve()
        profile["data_end"] = pd.Timestamp(profile["data_end"])
        start, end = profile["origins"]
        profile["origins"] = pd.date_range(start, end, freq="W-SUN")
        settings = cls(**profile)
        if settings.mode not in ("test", "live") or settings.horizon != 13:
            raise ValueError("Expected a test or live profile with a 13-week horizon.")
        if settings.origins.empty or settings.origins[-1] > settings.data_end:
            raise ValueError("The origin range must be within the input history.")
        if settings.mode == "live" and list(settings.origins) != [settings.data_end]:
            raise ValueError("A live profile must forecast from the last observed week.")
        if settings.mode == "test" and settings.origins[-1] + pd.Timedelta(weeks=13) > settings.data_end:
            raise ValueError("Test targets must fit within the input history.")
        return settings

    def initialize(self, target=None):
        if str(ENGINE) not in sys.path:
            sys.path.insert(0, str(ENGINE))
        target = Path(target or self.target).resolve()
        os.environ["HEAT_S4_TARGET"] = str(target)
        os.environ["HEAT_DATA_END"] = self.data_end.date().isoformat()
        from heat_dl import s4
        from heat_ml import data
        from heat_ml.common import release_lag

        if s4.S4_TARGET != target or s4.DATA_END != self.data_end:
            raise RuntimeError("Run each forecast profile in a separate Python process.")
        s4.TRANSFERS = self.reference_dir / "transfers.csv"
        s4.COMMON_416 = self.reference_dir / "t11_search_by_dong.csv"
        data.DONGS = self.reference_dir / "dong_codes.csv"
        release_lag.CALENDAR = self.reference_dir / "release_calendar.csv"
        release_lag.SUBWAY = self.reference_dir / "subway_weekly.csv.gz"
