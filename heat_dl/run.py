"""DL backtest on the team's midterm setting, scored exactly like heat_ml.v2.

python -m heat_dl.run --correction legacy --models linear mlp gru --out runs/legacy
  --correction  legacy = midterm (÷ Seoul factor ≈ 1.52 on 2024-08~10), daily_jan_did = 준혁 best,
                none = raw. (S4 will plug in here once 재민's file is shared.)
Origins, horizon, truth (raw weekly daily mean, 20–39, purposes 4+5+7) and WAPE scopes follow heat_ml.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from heat_ml.correction import PACKAGE as HEAT_ML, make_panel
from heat_ml.data import HORIZON, ORIGINS, WEEK, load_target
from heat_ml.segments import dong_types, week_types
from heat_ml.v2 import score

from .train import forecast
from .windows import Windows

CONFIGS = {
    "linear": {"model": "linear", "lr": 1e-3, "wd": 1e-3},
    "mlp": {"model": "mlp", "params": {"emb": 8, "hidden": 256, "dropout": 0.2}},
    "mlp_noemb": {"model": "mlp", "params": {"emb": 0, "hidden": 256, "dropout": 0.2}},
    "gru": {"model": "gru", "params": {"emb": 8, "hidden": 64, "dropout": 0.2}},
    "lstm": {"model": "lstm", "params": {"emb": 8, "hidden": 64, "dropout": 0.2}},
}
# 준혁's saved predictions on the same rows (heat_ml/run_*/predictions_<origin>.csv).
REFERENCES = {
    "legacy": [("run_v2_baseline_legacy", "arima_blend", "ref|arima_blend(대표 모델)"),
               ("run_v2_baseline_legacy", "lightgbm|only_means|blend", "ref|lightgbm|only_means|blend")],
    "daily_jan_did": [("run_v2_baseline_daily_jan_did", "arima_blend", "ref|arima_blend(대표 모델)"),
                      ("run_v2_final", "ridge|base_lag0_aligned+holiday+festival_sens+semester+semester_amp"
                       "|blend_aligned_level", "ref|ridge|v2_final_best")],
}
KEYS = ["origin", "unit", "week_end"]


def references(variant, origin):
    frames = []
    for run, column, label in REFERENCES.get(variant, []):
        path = HEAT_ML / run / f"predictions_{origin.date()}.csv"
        if not path.is_file():
            continue
        ref = pd.read_csv(path, dtype={"unit": str}, usecols=[*KEYS, column], parse_dates=["origin", "week_end"])
        frames.append(ref.rename(columns={column: label}).set_index(KEYS))
    return pd.concat(frames, axis=1).reset_index() if frames else None


def log_share(values, rows, units):
    s = values.iloc[rows].sum()
    return np.log(s / s.sum()).reindex(units)


def emerging(panel, origin, wide, columns, keep):
    """Emerging top-10% hit (P@10) and rank correlation on the 13-week share change vs a year earlier."""
    w = panel.weeks
    i = w.get_loc(origin)
    fut, ago = list(range(i + 1, i + 1 + HORIZON)), list(range(i + 1 - 52, i + 1 + HORIZON - 52))
    hist = panel.corrected(origin)
    base = log_share(hist, ago, panel.units)
    truths = {"raw": log_share(panel.raw, fut, panel.units) - base}
    if w[fut[-1]] <= panel.raw.dropna(how="all").index.max():
        late = panel.corrected(w[fut[-1]])
        truths["corrected"] = log_share(late, fut, panel.units) - log_share(late, ago, panel.units)
    preds = {"momentum(13주 변화)": log_share(hist, list(range(i - 12, i + 1)), panel.units)
             - log_share(hist, list(range(i - 64, i - 51)), panel.units),
             "change_4w(최근 4주 변화)": log_share(hist, list(range(i - 3, i + 1)), panel.units)
             - log_share(hist, list(range(i - 55, i - 51)), panel.units)}
    for column in columns:
        total = wide.pivot(index="week_end", columns="unit", values=column).sum()
        preds[column] = np.log(total / total.sum()).reindex(panel.units) - base
    rows = []
    k = int(round(keep.sum() * 0.10))
    for tname, g in truths.items():
        g = g[keep]
        top = set(g.nlargest(k).index)
        for name, p in preds.items():
            p = p[keep]
            rows.append({"origin": str(origin.date()), "truth": tname, "candidate": name,
                         "P@10": len(set(p.nlargest(k).index) & top) / k,
                         "spearman": float(p.rank().corr(g.rank()))})
    return rows, preds


def standard_table(wide, column, preds, keep, model_name):
    """Team format: dong_code8, origin_week, target_week, model, y_hat, share_hat, is_hot, is_emerging."""
    t = wide[["unit", "origin", "week_end", column]].rename(
        columns={"unit": "dong_code8", "origin": "origin_week", "week_end": "target_week", column: "y_hat"})
    t["share_hat"] = t.y_hat / t.groupby("target_week").y_hat.transform("sum")
    level = t.groupby("dong_code8").y_hat.sum()
    k = int(round(keep.sum() * 0.10))
    hot = set(level[keep.reindex(level.index)].nlargest(k).index)
    emer = set(preds[column][keep].nlargest(k).index)
    t["model"] = model_name
    t["is_hot"] = t.dong_code8.isin(hot)
    t["is_emerging"] = t.dong_code8.isin(emer)
    return t[["dong_code8", "origin_week", "target_week", "model", "y_hat", "share_hat", "is_hot", "is_emerging"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--correction", default="legacy")
    ap.add_argument("--models", nargs="+", default=["linear", "mlp", "gru", "lstm"])
    ap.add_argument("--history", type=int, default=26)
    ap.add_argument("--seeds", type=int, default=3, help="number of seeds, starting at --seed")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-epochs", type=int, default=150)
    ap.add_argument("--origins", nargs="*", default=None)
    ap.add_argument("--mask-train", action="store_true", help="drop anomaly-window target weeks from the training loss")
    ap.add_argument("--target", type=Path, default=HEAT_ML / "target_2023_2025.csv")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    target = load_target(args.target)
    panel = make_panel(args.correction, target)
    windows = Windows(panel, history=args.history)
    origins = ORIGINS if not args.origins else tuple(pd.to_datetime(args.origins))
    dongs, weeks = dong_types(target), week_types(panel.weeks)
    y2023 = panel.raw.loc["2023"].mean()
    keep = y2023 >= y2023.quantile(0.25)                       # HEAT size floor (2023 bottom 25% out)

    all_wide, emerging_rows, tables, meta = [], [], [], {}
    for origin in origins:
        frame = panel.examples([origin])[[*KEYS, "h", "y", "seasonal"]]
        wide = frame.copy()
        wide["naive"] = wide.unit.map(panel.corrected(origin).iloc[-1])       # last observed week
        for name in args.models:
            print(f"{origin.date()} {name}", flush=True)
            cfg = {**CONFIGS[name], "mask_train": args.mask_train}
            test, pred, info = forecast(cfg, windows, origin, seeds=tuple(range(args.seed, args.seed + args.seeds)),
                                        max_epochs=args.max_epochs)
            rows = pd.DataFrame({"unit": windows.units[test["unit"]].repeat(HORIZON),
                                 "week_end": np.tile(pd.date_range(origin + WEEK, periods=HORIZON, freq="W-SUN"),
                                                     len(test["unit"])),
                                 f"dl|{name}|standalone": pred.ravel()})
            wide = wide.merge(rows, on=["unit", "week_end"], how="left", validate="one_to_one")
            wide[f"dl|{name}|blend"] = (wide[f"dl|{name}|standalone"] + wide.seasonal) / 2
            meta[f"{origin.date()}|{name}"] = info
        ref = references(args.correction, origin)
        if ref is not None:
            wide = wide.merge(ref, on=KEYS, how="left", validate="one_to_one")
        columns = [c for c in wide.columns if "|" in c]
        rows, preds = emerging(panel, origin, wide, columns, keep)
        emerging_rows += rows
        for name in args.models:
            col = f"dl|{name}|standalone"
            tables.append(standard_table(wide, col, preds, keep, f"dl_{name}"))
        all_wide.append(wide)
        pd.concat(all_wide).to_csv(args.out / "predictions_wide.csv", index=False, encoding="utf-8-sig")

    data = pd.concat(all_wide, ignore_index=True)
    columns = ["naive", "seasonal", *[c for c in data.columns if "|" in c]]
    mean, by_origin, segments, coverage, _ = score(data, columns, dongs, weeks)
    if len(origins) != len(ORIGINS):
        mean = by_origin.loc[by_origin.horizon.eq("1-13")].pivot_table(
            index="candidate", columns=["scope", "origin"], values="wape")
    em = pd.DataFrame(emerging_rows)
    em_mean = em.groupby(["truth", "candidate"])[["P@10", "spearman"]].mean().round(3)
    for frame, name in ((mean, "mean_wape.csv"), (by_origin, "outer_wape.csv"), (segments, "segment_wape.csv"),
                        (coverage, "coverage.csv"), (em, "emerging_by_origin.csv")):
        frame.to_csv(args.out / name, index=not isinstance(frame.index, pd.RangeIndex), encoding="utf-8-sig")
    em_mean.to_csv(args.out / "emerging_mean.csv", encoding="utf-8-sig")
    pd.concat(tables).to_csv(args.out / "standard_predictions.csv", index=False, encoding="utf-8-sig")
    (args.out / "setup.json").write_text(json.dumps({
        "correction": args.correction, "factor_at_origins": {str(o.date()): panel.factor(o) for o in origins},
        "models": {m: CONFIGS[m] for m in args.models}, "mask_train": args.mask_train,
        "early_stopping": "WAPE on clean target weeks of origins c-26w and c-13w", "history_weeks": args.history, "seeds": args.seeds,
        "max_epochs": args.max_epochs, "seed_start": args.seed, "origins": [str(o.date()) for o in origins], "units": len(panel.units),
        "size_floor_units": int(keep.sum()), "truth": "raw weekly daily mean (uncorrected)",
        "training": meta}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(mean.round(2).to_string())
    print(em_mean.to_string())


if __name__ == "__main__":
    main()
