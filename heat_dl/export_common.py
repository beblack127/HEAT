"""Export 경호 DL lag forecasts (dl_v2, mlp_c) in the team common file format (config/dl_common_export_plan.yaml).

Usage:
  python -m heat_dl.export_common [--mlp-ref origin/kyungho-lag] [--verify-jaemin origin/jaemin] [--verify-jaehyun origin/jaehyun-search]

Format (identical to heat_ml/common/export_common.py and compatible with jaemin Scorer.load_dir):
  heat_ml/<model>/runs/s4_lag_fill_lastyear/ridge_<origin>.csv.gz
  columns: origin, unit, week_end, h, y, <model>  (last column = daily mean arrivals forecast)
  heat_ml/<model>/runs/s4_lag_fill_lastyear/ridge_<origin>.json  (audit metadata, leakage check)

No model refitting; reads saved 2025-08-31-bounded runs only (no 2025-09+ or 2026 data).
"""

import argparse
import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from heat_dl.s4 import Masked, S4Panel
from heat_ml.common.score_rule import COND, load_runs

ROOT = Path(__file__).resolve().parents[1]
MODE = "fill_lastyear"
H = 13
KEYS = ["origin", "unit", "week_end", "h", "y"]
RIDGE_COL = f"{COND}|blend_aligned_level"


def git_show_bytes(ref: str, relpath: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(ROOT), "show", f"{ref}:{relpath}"])


def git_rev_short(ref: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", ref], text=True).strip()


def load_mlp_origin(origin_str: str, mlp_dir: Path | None, mlp_ref: str):
    rel_csv = f"heat_dl/runs/s4_lag_{MODE}/c_mlp_{origin_str}.csv.gz"
    rel_json = f"heat_dl/runs/s4_lag_{MODE}/c_mlp_{origin_str}.json"
    if mlp_dir is not None:
        df = pd.read_csv(mlp_dir / f"c_mlp_{origin_str}.csv.gz", dtype={"unit": str})
        audit = json.loads((mlp_dir / f"c_mlp_{origin_str}.json").read_text(encoding="utf-8"))
    else:
        raw_csv = git_show_bytes(mlp_ref, rel_csv)
        df = pd.read_csv(io.BytesIO(raw_csv), compression="gzip", dtype={"unit": str})
        audit = json.loads(git_show_bytes(mlp_ref, rel_json).decode("utf-8"))
    seed_cols = [c for c in df.columns if c.startswith("seed")]
    assert seed_cols == ["seed42", "seed43", "seed44"], f"Unexpected seed cols: {seed_cols}"
    df["mlp_c"] = df[seed_cols].mean(axis=1)
    return df[["origin", "unit", "week_end", "h", "mlp_c"]], audit


def write_common(path: Path, frame: pd.DataFrame, audit: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.gz")
    frame.to_csv(tmp, index=False, compression="gzip")
    tmp.replace(path)
    path.with_suffix("").with_suffix(".json").write_text(
        json.dumps(audit, ensure_ascii=False, default=str), encoding="utf-8"
    )


def level_wape_check(run_dir: Path, col: str, M: Masked, level_origins: list[pd.Timestamp]) -> float:
    runs = load_runs(run_dir)
    vals = []
    for origin in level_origins:
        frame = runs[origin]
        o = int(M.weeks.get_loc(origin))
        t = np.arange(o + 1, o + H + 1)
        keep = ~np.isin(M.dongs, list(M.transfer_affected(o, H)))
        P = frame.pivot(index="h", columns="unit", values=col).reindex(columns=M.dongs).to_numpy(float)
        sel = (~M.mask[t])[:, None] & keep[None, :] & np.isfinite(P)
        Y = M.W[t]
        vals.append(100.0 * float(np.abs(Y - P)[sel].sum() / Y[sel].sum()))
    return round(float(np.mean(vals)), 4)


def verify_with_jaemin_scorer(
    jaemin_ref: str,
    jaehyun_ref: str,
    dl_v2_dir: Path,
    mlp_c_dir: Path,
    out_dir: Path,
) -> dict:
    with tempfile.TemporaryDirectory(prefix="heat_scorer_") as td:
        tmp = Path(td)
        (tmp / "src/common_score").mkdir(parents=True)
        (tmp / "src/common_score/__init__.py").write_text("", encoding="utf-8")
        (tmp / "src/common_score/scoring.py").write_bytes(git_show_bytes(jaemin_ref, "src/common_score/scoring.py"))
        steps_path = tmp / "steps.csv"
        steps_path.write_bytes(git_show_bytes(jaemin_ref, "data/processed/steps/steps.csv"))
        peaks_path = tmp / "B_peaks_explained.csv"
        peaks_path.write_bytes(git_show_bytes(jaehyun_ref, "reports/events_jh/B_peaks_explained.csv"))
        types_path = tmp / "cause_types_by_origin.csv"
        types_path.write_bytes(git_show_bytes(jaehyun_ref, "data/processed/types/cause_types_by_origin.csv"))

        sys.path.insert(0, str(tmp))
        from src.common_score.scoring import Scorer, by_type_table

        S = Scorer(
            jc=ROOT,
            peaks=peaks_path,
            source=ROOT / "data/processed/diagnose_source_change.json",
            steps=steps_path,
        )
        ridge = S.load_dir(ROOT / f"heat_ml/common/runs/s4_lag_{MODE}", col=RIDGE_COL)
        dl_v2 = S.load_dir(dl_v2_dir)
        mlp_c = S.load_dir(mlp_c_dir)
        cands = {"ridge v2_final": ridge, "dl_v2": dl_v2, "mlp_c": mlp_c}

        names = {
            "C1": "행사장", "C2": "한강·공원", "C3": "대학가", "C4": "업무지구",
            "C5": "관광·도심", "C6": "발달상권", "C7": "신흥 변화", "C8": "주거",
        }
        types = pd.read_csv(types_path, dtype={"unit": str}, parse_dates=["origin"])
        types = types.rename(columns={"ctype": "type"})[["origin", "unit", "type"]]
        types["type"] = types["type"].map(names)

        em = S.score_emerging(cands, MODE, types=types)
        lv = S.score_level(cands, MODE, types=types)

        em_all = em[em["type"] == "all"].drop(columns="type")
        lv_all = lv[lv["type"] == "all"].drop(columns="type")

        out_dir.mkdir(parents=True, exist_ok=True)
        em_all.to_csv(out_dir / "emerging_by_origin.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
        lv_all.to_csv(out_dir / "level_by_origin.csv", index=False, encoding="utf-8-sig", float_format="%.5f")

        bt = by_type_table(em, lv)
        bt["emerging"].to_csv(out_dir / "by_type_emerging.csv", encoding="utf-8-sig", float_format="%.4f")
        bt["level"].to_csv(out_dir / "by_type_level.csv", encoding="utf-8-sig", float_format="%.4f")

        em_mean = em_all.groupby("candidate").mean(numeric_only=True).round(4).to_dict(orient="index")
        lv_mean = lv_all.groupby("candidate").mean(numeric_only=True).round(4).to_dict(orient="index")
        judgements = {
            "emerging_dl_v2_vs_ridge": S.judge(em_all, MODE, "dl_v2", "ridge v2_final", "P@10_clean", True, 0.02, "spearman_clean"),
            "emerging_mlp_c_vs_ridge": S.judge(em_all, MODE, "mlp_c", "ridge v2_final", "P@10_clean", True, 0.02, "spearman_clean"),
            "level_dl_v2_vs_baseline_v2_e13": S.judge(lv_all, MODE, "dl_v2", "baseline_v2", "e13_median", False, 0.0005),
            "level_mlp_c_vs_baseline_v2_e13": S.judge(lv_all, MODE, "mlp_c", "baseline_v2", "e13_median", False, 0.0005),
            "level_dl_v2_vs_baseline_v2_wape": S.judge(lv_all, MODE, "dl_v2", "baseline_v2", "wape_weekly", False),
        }
        return {
            "jaemin_ref": f"{jaemin_ref} ({git_rev_short(jaemin_ref)})",
            "jaehyun_ref": f"{jaehyun_ref} ({git_rev_short(jaehyun_ref)})",
            "emerging_mean": em_mean,
            "level_mean": lv_mean,
            "judgements": judgements,
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mlp-dir", type=Path, default=None, help="Local dir containing c_mlp_*.csv.gz (else read from --mlp-ref)")
    ap.add_argument("--mlp-ref", default="origin/kyungho-lag")
    ap.add_argument("--verify-jaemin", default="origin/jaemin")
    ap.add_argument("--verify-jaehyun", default="origin/jaehyun-search")
    ap.add_argument("--out-report", type=Path, default=ROOT / "reports/dl_common_export")
    args = ap.parse_args()

    ridge_dir = ROOT / f"heat_ml/common/runs/s4_lag_{MODE}"
    ridge_files = sorted(ridge_dir.glob("ridge_*.csv.gz"))
    assert len(ridge_files) == 51, f"Expected 51 ridge origins, got {len(ridge_files)}"

    mlp_rev = git_rev_short(args.mlp_ref) if args.mlp_dir is None else "local"
    head_rev = git_rev_short("HEAD")

    dl_v2_dir = ROOT / f"heat_ml/dl_v2/runs/s4_lag_{MODE}"
    mlp_c_dir = ROOT / f"heat_ml/mlp_c/runs/s4_lag_{MODE}"

    total_rows = 0
    leak_violations = 0
    origins_done = []

    for rf in ridge_files:
        origin_str = rf.name.removeprefix("ridge_").removesuffix(".csv.gz")
        r_df = pd.read_csv(rf, dtype={"unit": str})
        r_audit = json.loads(rf.with_suffix("").with_suffix(".json").read_text(encoding="utf-8"))
        m_df, m_audit = load_mlp_origin(origin_str, args.mlp_dir, args.mlp_ref)

        merged = r_df[KEYS + [RIDGE_COL]].merge(
            m_df, on=["origin", "unit", "week_end", "h"], how="inner", validate="one_to_one"
        )
        assert len(merged) == len(r_df) == 426 * H, f"Row mismatch at {origin_str}: {len(merged)} vs {len(r_df)}"
        assert np.isfinite(merged[RIDGE_COL]).all() and np.isfinite(merged["mlp_c"]).all(), f"Non-finite at {origin_str}"

        known_week = r_audit["known_week"]
        assert known_week == m_audit["known_week"], f"known_week mismatch at {origin_str}"
        r_last = r_audit["last_label"]
        m_last = m_audit["full_last_label"]
        if r_last > known_week or m_last > known_week:
            leak_violations += 1
        assert leak_violations == 0, f"Release lag violation at {origin_str}: ridge={r_last}, mlp={m_last}, known={known_week}"

        # 1) dl_v2 = 0.5 * ridge_v2_final + 0.5 * mlp_c
        dl_frame = merged[KEYS].copy()
        dl_frame["dl_v2"] = 0.5 * (merged[RIDGE_COL] + merged["mlp_c"])
        dl_audit = {
            "model": "dl_v2",
            "definition": "0.5 * ridge v2_final (blend_aligned_level) + 0.5 * c_mlp mean(seed42..44)",
            "mode": MODE,
            "origin": origin_str,
            "known_week": known_week,
            "last_label": max(r_last, m_last),
            "ridge_last_label": r_last,
            "mlp_last_label": m_last,
            "ridge_source": f"junhyeok-common (HEAD {head_rev})",
            "mlp_source": f"{args.mlp_ref} ({mlp_rev})",
            "mlp_early_stopping": m_audit.get("early_stopping"),
            "mlp_seeds": [s["seed"] for s in m_audit.get("seeds", [])],
        }
        write_common(dl_v2_dir / f"ridge_{origin_str}.csv.gz", dl_frame, dl_audit)

        # 2) mlp_c standalone
        mlp_frame = merged[KEYS].copy()
        mlp_frame["mlp_c"] = merged["mlp_c"]
        mlp_audit = {
            "model": "mlp_c",
            "definition": "c_mlp mean(seed42..44) under release lag fill_lastyear",
            "mode": MODE,
            "origin": origin_str,
            "known_week": known_week,
            "last_label": m_last,
            "mlp_source": f"{args.mlp_ref} ({mlp_rev})",
            "mlp_early_stopping": m_audit.get("early_stopping"),
            "mlp_seeds": [s["seed"] for s in m_audit.get("seeds", [])],
        }
        write_common(mlp_c_dir / f"ridge_{origin_str}.csv.gz", mlp_frame, mlp_audit)

        total_rows += len(merged)
        origins_done.append(origin_str)

    # Verify WAPE directly against reports/release_lag level origins (40 origins)
    panel = S4Panel()
    M = Masked(panel)
    level_origins = sorted(
        pd.read_csv(ROOT / "reports/release_lag/level_by_origin.csv", parse_dates=["origin"])
        .query("mode == 'none'")
        .origin.unique()
    )
    checks = {
        "mode": MODE,
        "origins": len(origins_done),
        "origin_range": [origins_done[0], origins_done[-1]],
        "total_rows_per_model": total_rows,
        "release_lag_violations": leak_violations,
        "level_wape_40_direct": {
            "dl_v2": level_wape_check(dl_v2_dir, "dl_v2", M, level_origins),
            "mlp_c": level_wape_check(mlp_c_dir, "mlp_c", M, level_origins),
            "expected_report_1205": {"dl_v2": 7.73, "mlp_c": 8.45},
        },
    }

    checks["jaemin_scorer"] = verify_with_jaemin_scorer(
        args.verify_jaemin, args.verify_jaehyun, dl_v2_dir, mlp_c_dir, args.out_report
    )
    args.out_report.mkdir(parents=True, exist_ok=True)
    (args.out_report / "summary.json").write_text(
        json.dumps(checks, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps(checks, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
