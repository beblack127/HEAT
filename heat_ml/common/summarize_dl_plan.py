"""Score and summarise config/dl_plan.yaml after all runs (heat_ml.common.run_dl_plan.sh).

python -m heat_ml.common.summarize_dl_plan

1. 경호's GRU (c) forecasts (heat_dl/runs/s4_masked/forecasts, mean of seeds 42-44) are written in the runner layout
   as kh_gru_c (S4, 34 origins), the control the plan names.
2. heat_ml.common.score_rule with every candidate and control -> reports/dl_v2/scores/.
3. Decision table (plan `decision`): primary column per candidate vs ridge v2_final (S4, transfer dongs out), revised
   condition 5 (bootstrap share >= 0.80 under >= 3 of 4 corrections), the 11 origins that do not overlap the setting
   choice (target ends by 2024-10-27), controls, ROC/PR-AUC. -> reports/dl_v2/decision.json, tables printed.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from heat_dl.s4 import Masked, S4Panel, topk

from .score_rule import COND, H, blocks, load_runs, mat, mbb

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "heat_ml/common/runs"
OUT = ROOT / "reports/dl_v2"
MODELS = ["dl_xrank", "dl_graph", "dl_xrank_l0", "dl_graph_placebo", "dl_gru_c", "kh_gru_c", "zs_chronos", "zs_timesfm"]
PRIMARY = {"dl_xrank": "dl_xrank standalone", "dl_graph": "dl_graph standalone",
           "zs_chronos": "zs_chronos", "zs_timesfm": "zs_timesfm"}
JUDGED = ["dl_xrank", "dl_graph"]
CONTROLS = {"dl_xrank": ["dl_xrank_l0 standalone"],
            "dl_graph": ["dl_graph_placebo standalone", "dl_gru_c standalone", "kh_gru_c standalone"]}
NONOVERLAP_END = pd.Timestamp("2024-10-27")
CHAMP = "ridge v2_final"


def write_kh_gru():
    out = RUNS / "models/kh_gru_c/s4"
    out.mkdir(parents=True, exist_ok=True)
    ridge = load_runs(RUNS / "s4")
    for f in sorted((ROOT / "heat_dl/runs/s4_masked/forecasts").glob("c_gru_*.csv.gz")):
        origin = pd.Timestamp(f.name[6:16])
        path = out / f"kh_gru_c_{origin.date()}.csv.gz"
        if path.is_file():
            continue
        kh = pd.read_csv(f, dtype={"unit": str})
        kh["standalone"] = kh[["seed42", "seed43", "seed44"]].mean(axis=1)
        base = ridge[origin][["origin", "unit", "week_end", "h", "y", "seasonal", "seasonal_aligned_level"]].copy()
        wide = base.merge(kh[["unit", "h", "standalone"]], on=["unit", "h"], how="left")
        miss = wide.standalone.isna()
        wide.loc[miss, "standalone"] = wide.loc[miss, "seasonal_aligned_level"]
        wide["blend_aligned_level"] = (wide.standalone + wide.seasonal_aligned_level) / 2
        wide.to_csv(path, index=False, compression="gzip")


def paired(em, cand, ref, correction="S4", transfer="notransfer"):
    part = em.loc[em.correction.eq(correction) & em.transfer.eq(transfer)]
    p = part.pivot_table(index="origin", columns="candidate", values=["P@10", "spearman"]).dropna()
    return p["P@10"][cand] - p["P@10"][ref], p["spearman"][cand] - p["spearman"][ref], p


def compare(em, cand, ref):
    d, ds, p = paired(em, cand, ref)
    lo, hi, share = mbb(d.to_numpy())
    early = d.index + pd.Timedelta(weeks=H) <= NONOVERLAP_END
    shares = {}
    for label in ("S4", "none", "midterm /1.52", "per-dong"):
        try:
            dd, _, _ = paired(em, cand, ref, label)
            shares[label] = round(mbb(dd.to_numpy())[2], 3) if len(dd) else None
        except KeyError:
            shares[label] = None
    bl = blocks(list(d.index), d.to_numpy())
    out = {"origins": len(d), "P@10": [round(p["P@10"][cand].mean(), 4), round(p["P@10"][ref].mean(), 4)],
           "spearman": [round(p["spearman"][cand].mean(), 4), round(p["spearman"][ref].mean(), 4)],
           "better_equal_worse": [int((d > 1e-9).sum()), int((d.abs() <= 1e-9).sum()), int((d < -1e-9).sum())],
           "blocks": bl, "bootstrap_95": [round(lo, 4), round(hi, 4)], "bootstrap_share": round(share, 3),
           "share_by_correction": shares,
           "nonoverlap_11": {"origins": int(early.sum()), "P@10_diff": round(float(d[early].mean()), 4)}}
    out["checks"] = {
        "0_all_34": len(d) == 34,
        "1_mean_P@10_higher": bool(d.mean() > 0),
        "2_bootstrap>=0.90": bool(share >= 0.90),
        "3_blocks_won>=lost": bool(bl[0] >= bl[2]),
        "4_spearman_not_lower_by_0.01": bool(ds.mean() >= -0.01),
        "5_revised_>=0.80_in_3_of_4": bool(sum((v or 0) >= 0.80 for v in shares.values()) >= 3),
    }
    out["passes"] = all(out["checks"].values())
    return out


def auc_table(cands):
    """ROC/PR-AUC per origin (S4, transfer dongs out), as heat_ml.common.plot_roc_pr."""
    s4 = S4Panel()
    M = Masked(s4)
    units = list(s4.units)
    jcols = [units.index(d) for d in M.dongs]
    sources = {CHAMP: (load_runs(RUNS / "s4"), f"{COND}|blend_aligned_level")}
    for label in cands:
        name, _, kind = label.partition(" ")
        sources[label] = (load_runs(RUNS / f"models/{name}/s4", name), "standalone" if kind else "blend_aligned_level")
    rows = []
    for o in M.origins(H):
        g, _ = M.truth(o, H)
        keep = ~np.isin(M.kdongs, list(M.transfer_affected(o, H)))
        y = np.zeros(keep.sum(), int)
        y[list(topk(g[keep]))] = 1
        for label, (runs, col) in sources.items():
            if M.weeks[o] not in runs:
                continue
            s = M.predicted_change(o, H, mat(runs[M.weeks[o]], col, units)[:, jcols])[keep]
            rows.append({"origin": M.weeks[o], "candidate": label, "roc_auc": roc_auc_score(y, s),
                         "pr_auc": average_precision_score(y, s)})
    t = pd.DataFrame(rows)
    return t.groupby("candidate")[["roc_auc", "pr_auc"]].mean().round(3).to_dict("index")


def main():
    write_kh_gru()
    scores = OUT / "scores"
    cmd = [sys.executable, "-m", "heat_ml.common.score_rule", "--runs", str(RUNS), "--out", str(scores)]
    for m in MODELS:
        cmd += ["--model", m]
    subprocess.run(cmd, check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    em = pd.read_csv(scores / "emerging_by_origin.csv", parse_dates=["origin"])
    summary = json.loads((scores / "summary.json").read_text(encoding="utf-8"))
    decision = {"vs_ridge": {}, "vs_blend": {}, "controls": {}, "level": summary["level"],
                "level_missing": summary.get("level_missing")}
    for m, label in PRIMARY.items():
        decision["vs_ridge"][label] = compare(em, label, CHAMP)
        decision["vs_blend"][label] = {k: summary["emerging"][label]["notransfer"][k]
                                       for k in ("checks", "replaces_blend")}
    for m, ctrls in CONTROLS.items():
        for c in ctrls:
            decision["controls"][f"{PRIMARY[m]} vs {c}"] = compare(em, PRIMARY[m], c)
    decision["auc"] = auc_table([*PRIMARY.values(), *(c for v in CONTROLS.values() for c in v)])
    (OUT / "decision.json").write_text(json.dumps(decision, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(decision, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
