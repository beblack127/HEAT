"""DL MLP (variant c) under the release lag (config/dl_lag_plan.yaml), 준혁 heat_ml/common/release_lag.py rule.

python -m heat_dl.lag --mode fill_lastyear --out heat_dl/runs/s4_lag_fill_lastyear --workers 4

Every sample (forecast origin p, every training origin s, both validation origins) is built from the history known
at its own origin: S4 <= a(s), weeks a(s)+1..s filled by release_lag.gap_fill(mode). Labels (true S4) of a fit at
forecast origin c end on or before a(c); early stopping uses the two 13-week blocks ending at a(c).
Model, inputs and hyper-parameters are those of heat_dl/runs/s4_masked c_mlp (run_common.py, variant c, 3 seeds).
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from heat_ml.common.release_lag import check_calendar, gap_fill, last_known_week
from heat_ml.common.run_ridge import origin_dates
from heat_ml.data import HORIZON, WEEK

from .run import CONFIGS
from .run_common import VARIANTS, claim
from .s4 import S4Panel
from .train import fit, predict
from .windows import Windows


class LagSamples:
    """Windows samples, one origin at a time, each from the history known at that origin (cached)."""

    def __init__(self, panel, mode, variant="c", history=26):
        self.panel, self.mode = panel, mode
        self.windows = Windows(panel, history=history, **VARIANTS[variant])
        self.truth = panel.s4                                  # labels (true S4)
        self.cache = {}

    def history_at(self, s):
        a = last_known_week(s)
        hist = self.truth.loc[:s].copy()
        if self.mode == "none" or a >= s:
            return hist, a
        known = self.truth.loc[:a]
        hist.loc[a + WEEK:s] = np.nan
        for w, v in gap_fill(known, a, s, self.mode).items():
            hist.loc[w] = v.reindex(hist.columns).to_numpy()
        return hist, a

    def sample(self, s, labels=True):
        key = (s, labels)
        if key not in self.cache:
            hist, _ = self.history_at(s)
            self.cache[key] = self.windows.build(hist, [s], self.truth if labels else None)
        return self.cache[key]

    def many(self, origins):
        parts = [self.sample(s) for s in origins]
        parts = [p for p in parts if len(p["unit"])]
        if not parts:
            return None
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def forecast_lag(cfg, LS, origin, seeds, max_epochs=150):
    a = last_known_week(origin) if LS.mode != "none" else origin
    W = LS.windows
    all_origins = W.training_origins(a)                       # labels end <= a
    inner = a - 2 * HORIZON * WEEK
    valid = LS.many([inner, a - HORIZON * WEEK])
    train_es = LS.many(list(all_origins[all_origins <= inner - HORIZON * WEEK]))
    full = LS.many(list(all_origins))
    test = LS.sample(origin, labels=False)
    for name, part in (("valid", valid), ("train_es", train_es), ("full", full)):
        if part is None:
            continue
        last = pd.Timestamp(part["origin"].max()) + HORIZON * WEEK
        assert last <= a, f"{name} labels reach {last.date()} after the known week {a.date()}"
    n_units = len(W.units)
    preds, audits = [], []
    for seed in seeds:
        if train_es is None:                                  # earliest lagged origins: no labels before the blocks
            audit = {"best_epoch": 1, "best_valid_wape": None}
        else:
            _, _, audit = fit(cfg, train_es, n_units, max_epochs, seed, valid, standardize=W.standardize)
        epochs = max(audit["best_epoch"], 1)
        model, stats, _ = fit(cfg, full, n_units, epochs, seed, standardize=W.standardize)
        preds.append(predict(model, stats, test))
        audits.append({"seed": seed, "epochs": epochs, "valid_wape": audit["best_valid_wape"]})
    meta = {"known_week": str(a.date()), "full_last_label": str((pd.Timestamp(full["origin"].max()) + HORIZON * WEEK).date()),
            "valid_origins": sorted({str(o)[:10] for o in valid["origin"]}), "full_rows": len(full["unit"]),
            "test_rows": len(test["unit"]), "early_stopping": train_es is not None, "seeds": audits}
    return test, np.stack(preds), meta


def worker(args, todo):
    panel = S4Panel()
    LS = LagSamples(panel, args.mode)
    seeds = tuple(range(42, 45))
    for o in todo:
        name = f"c_mlp_{o.date()}"
        done, lock = args.out / f"{name}.csv.gz", args.out / f"{name}.lock"
        if done.is_file() or not claim(lock):
            continue
        t0 = time.time()
        test, pred, info = forecast_lag({**CONFIGS["mlp"]}, LS, o, seeds)
        units = LS.windows.units[test["unit"]]
        weeks = pd.date_range(o + WEEK, periods=HORIZON, freq="W-SUN")
        frame = pd.DataFrame({"unit": np.repeat(units, HORIZON), "week_end": np.tile(weeks, len(units)),
                              "h": np.tile(np.arange(1, HORIZON + 1), len(units))})
        for k, seed in enumerate(seeds):
            frame[f"seed{seed}"] = pred[k].ravel()
        frame.insert(0, "origin", o)
        tmp = args.out / f"{name}.tmp.csv.gz"
        frame.to_csv(tmp, index=False, compression="gzip")
        tmp.replace(done)
        info.update(mode=args.mode, origin=str(o.date()), seconds=round(time.time() - t0, 1))
        (args.out / f"{name}.json").write_text(json.dumps(info, default=str))
        lock.unlink(missing_ok=True)
        print(f"[{os.getpid()}] {name} {info['seconds']}s known={info['known_week']} last_label={info['full_last_label']} "
              f"epochs={[s['epochs'] for s in info['seeds']]}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["fill_lastyear", "fill_avg", "none"], default="fill_lastyear")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    if args.mode == "fill_avg":
        raise SystemExit("fill_avg not in the plan")
    check_calendar()
    args.out.mkdir(parents=True, exist_ok=True)
    origins = sorted(set(origin_dates("masked13")) | set(origin_dates("pool40")))
    if args.only:
        origins = [pd.Timestamp(x) for x in args.only]
    if args.workers > 1:
        from multiprocessing import get_context
        procs = [get_context("fork").Process(target=worker, args=(args, origins[k::args.workers])) for k in range(args.workers)]
        for p in procs:
            p.start()
        for p in procs:
            p.join()
    else:
        worker(args, origins)


if __name__ == "__main__":
    main()
