"""Common scoring with the metrics agreed on Slack (config/common_scoring.yaml). Thin runner over scoring.Scorer.

Usage:
  python src/common_score/score_common.py --jc <junhyeok-common checkout> --mlp <dir with heat_dl/runs/s4_lag_*> \
      --peaks <B_peaks_explained.csv> --source <diagnose_source_change.json> --out reports/common_score [--a_ens <dir>]
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common_score.scoring import H, MODES, Scorer

ap = argparse.ArgumentParser()
for k in ("jc", "mlp", "peaks", "source", "out"):
    ap.add_argument(f"--{k}", required=True)
ap.add_argument("--a_ens", default=None)
A = ap.parse_args()
OUT = Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
S = Scorer(A.jc, A.peaks, A.source)
from heat_ml.common.score_rule import COND


def mlp_runs(mode):
    out = {}
    for f in sorted((Path(A.mlp) / f"heat_dl/runs/s4_lag_{mode}").glob("c_mlp_*.csv.gz")):
        d = pd.read_csv(f, dtype={"unit": str}, parse_dates=["origin", "week_end"])
        d["p"] = d[[c for c in d.columns if c.startswith("seed")]].mean(axis=1)
        out[d.origin.iloc[0]] = d.pivot(index="h", columns="unit", values="p").reindex(columns=S.units).to_numpy(float)[:, S.jcols]
    return out


def a_ens_runs(mode):
    if not A.a_ens:
        return {}
    p = Path(A.a_ens) / ("s4" if mode == "none" else f"s4_lag_{mode}")
    return S.load_dir(p) if p.exists() else {}


# 준혁 v2_ly (junhyeok-common 4a8b8e7 / 26320ec, heat_ml/common/score_v2_shift.make), added 2026-12-06 at his request
try:
    from heat_ml.common.score_v2_shift import make as _v2make
    V2SHIFT = _v2make(S.s4, S.M, S.LH)[0]
except ImportError:
    V2SHIFT = None

em_all, lv_all = [], []
for mode in MODES:
    R = S.load_dir(S.jc / ("heat_ml/common/runs/s4" if mode == "none" else f"heat_ml/common/runs/s4_lag_{mode}"),
                   col=f"{COND}|blend_aligned_level")
    ML, AE = mlp_runs(mode), a_ens_runs(mode)
    cands = {"ridge v2_final": R, "DL v2": {o: 0.5 * (R[o] + ML[o]) for o in R if o in ML}}
    if AE:
        cands["a_ens"] = AE
    em_all.append(S.score_emerging(cands, mode))
    lev = {}
    if V2SHIFT:
        V2LY = V2SHIFT(mode, "v2_ly"); LV = S.builtin_level(mode)
        lev["v2_ly"] = V2LY
        # diagnostic only (made after seeing v2_ly vs gate, 2026-12-06): gate's shape-only forecast on its switched
        # dongs, v2_ly elsewhere; not a judged candidate
        lev["v2_ly+gate (diag)"] = {o: np.where(LV[o]["gate"] != LV[o]["baseline_v2"], LV[o]["gate"], V2LY[o]) for o in V2LY if o in LV}
    lev.update(cands)
    lv_all.append(S.score_level(lev, mode))
em, lv = pd.concat(em_all, ignore_index=True), pd.concat(lv_all, ignore_index=True)
em, lv = em.drop(columns="type"), lv.drop(columns="type")      # no types here: all rows are Seoul-wide
em.to_csv(OUT / "emerging_by_origin.csv", index=False, encoding="utf-8-sig", float_format="%.5f")
lv.to_csv(OUT / "level_by_origin.csv", index=False, encoding="utf-8-sig", float_format="%.5f")

summ = {"spec": "config/common_scoring.yaml", "main_mode": "fill_lastyear",
        "emerging_mean": em.groupby(["mode", "candidate"]).mean(numeric_only=True).round(4).reset_index().to_dict(orient="records"),
        "level_mean": lv.groupby(["mode", "candidate"]).mean(numeric_only=True).round(4).reset_index().to_dict(orient="records"),
        "judgement": {}}
for mode in MODES:
    j = {}
    for c in em.candidate.unique():
        if c != "ridge v2_final":
            for col in ("P@10_clean", "P@10_clean_no_steps", "P@10_clean_no_spikes"):
                j[f"emerging|{c} vs ridge v2_final|{col}"] = S.judge(em, mode, c, "ridge v2_final", col, True, 0.02, "spearman_clean")
    for col in ("P@10_clean", "P@10_clean_no_steps", "P@10_clean_no_spikes"):
        j[f"emerging|ridge v2_final vs blend|{col}"] = S.judge(em, mode, "ridge v2_final", "blend", col, True, 0.02, "spearman_clean")
    for c in lv.candidate.unique():
        if c != "baseline_v2":
            j[f"level|{c} vs baseline_v2|e13_median"] = S.judge(lv, mode, c, "baseline_v2", "e13_median", False)
            j[f"level|{c} vs baseline_v2|wape_weekly (old)"] = S.judge(lv, mode, c, "baseline_v2", "wape_weekly", False)
    summ["judgement"][mode] = j
(OUT / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
print(em.groupby(["mode", "candidate"]).mean(numeric_only=True).round(4).to_string())
print(lv.groupby(["mode", "candidate"]).mean(numeric_only=True).round(4).to_string())
