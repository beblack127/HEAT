"""DL forecasts under the team common setting (S4 input, raw truth, 재민's masked origins), with input ablation.

python -m heat_dl.run_common --correction none --target data/processed/mobility/target_2023_2025_s4.csv \
    --out heat_dl/runs/s4_masked --variants c a b --models gru mlp linear --horizons 13 --workers 2

Variants (the 1:1 default + residual structure is unchanged in all of them):
  a  original DL inputs (as in REPORT_2026-11-28)
  b  a + 기저 단계 (static: 작년 같은 4주 비중 - 작년 목표 13주 비중, with availability flag)
  c  b - log 규모 (log scale input removed)  <- main variant
Origins: union of 재민's masked origins for the given horizons (heat_dl.s4.Masked.origins), 13 weeks always.
One checkpoint file per (variant, model, origin) under <out>/forecasts/, so partial runs survive; workers claim
tasks with exclusive lock files, so several processes can share one task list.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from heat_ml.data import HORIZON, WEEK

from .run import CONFIGS
from .s4 import S4_TARGET, Masked, make_panel
from .train import forecast
from .windows import Windows

VARIANTS = {"a": dict(base_step=False, log_scale=True), "b": dict(base_step=True, log_scale=True),
            "c": dict(base_step=True, log_scale=False)}


def tasks(variants, models, origins_by_h):
    """Priority order: for each variant (in the given order), the 13-week origins first, then the extra
    origins needed only by shorter horizons."""
    main = origins_by_h.get(13, [])
    extra = sorted({o for h, os_ in origins_by_h.items() if h != 13 for o in os_} - set(main))
    out = []
    for v in variants:
        for group in (main, extra):
            for o in group:
                for m in models:
                    out.append((v, m, o))
    return out


def claim(path):
    try:
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        return True
    except FileExistsError:
        return False


def worker(args, todo, panel):
    fc = args.out / "forecasts"
    windows = {}
    for v, m, o in todo:
        name = f"{v}_{m}_{o.date()}"
        done, lock = fc / f"{name}.csv.gz", fc / f"{name}.lock"
        if done.is_file() or not claim(lock):
            continue
        if v not in windows:
            windows[v] = Windows(panel, history=args.history, **VARIANTS[v])
        t0 = time.time()
        test, pred, info = forecast({**CONFIGS[m]}, windows[v], o, seeds=tuple(range(args.seed, args.seed + args.seeds)),
                                    max_epochs=args.max_epochs, per_seed=True)
        units = windows[v].units[test["unit"]]
        weeks = pd.date_range(o + WEEK, periods=HORIZON, freq="W-SUN")
        frame = pd.DataFrame({"unit": np.repeat(units, HORIZON), "week_end": np.tile(weeks, len(units)),
                              "h": np.tile(np.arange(1, HORIZON + 1), len(units))})
        for k, seed in enumerate(range(args.seed, args.seed + args.seeds)):
            frame[f"seed{seed}"] = pred[k].ravel()
        frame.insert(0, "origin", o)
        tmp = fc / f"{name}.tmp.csv.gz"
        frame.to_csv(tmp, index=False, compression="gzip")
        tmp.replace(done)
        info.update(variant=v, model=m, origin=str(o.date()), seconds=round(time.time() - t0, 1),
                    static_inputs=windows[v].static_names)
        (fc / f"{name}.json").write_text(json.dumps(info, default=str, ensure_ascii=False))
        lock.unlink(missing_ok=True)
        print(f"[{os.getpid()}] {name} {info['seconds']}s epochs={[s['epochs'] for s in info['seeds']]}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--correction", default="none")
    ap.add_argument("--target", type=Path, default=S4_TARGET)
    ap.add_argument("--variants", nargs="+", default=["c", "a", "b"])
    ap.add_argument("--models", nargs="+", default=["gru", "mlp", "linear"])
    ap.add_argument("--horizons", nargs="+", type=int, default=[13])
    ap.add_argument("--history", type=int, default=26)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-epochs", type=int, default=150)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--list", action="store_true", help="print the task list and exit")
    args = ap.parse_args()
    (args.out / "forecasts").mkdir(parents=True, exist_ok=True)

    panel = make_panel(args.correction, args.target)
    masked = Masked(panel)
    origins_by_h = {h: [masked.weeks[o] for o in masked.origins(h)] for h in sorted(set(args.horizons) | {13})}
    todo = tasks(args.variants, args.models, origins_by_h)
    (args.out / "origins.json").write_text(json.dumps({h: [str(o.date()) for o in os_] for h, os_ in origins_by_h.items()}))
    print({h: len(v) for h, v in origins_by_h.items()}, "tasks", len(todo), flush=True)
    if args.list:
        return
    if args.workers > 1:
        from multiprocessing import get_context
        ctx = get_context("fork")
        procs = [ctx.Process(target=worker, args=(args, todo, panel)) for _ in range(args.workers)]
        for p in procs:
            p.start()
        for p in procs:
            p.join()
    else:
        worker(args, todo, panel)


if __name__ == "__main__":
    main()
