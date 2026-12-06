"""Independent check of 준혁 ridge v2_final on the emerging task (2026-11-30).

Re-scores 준혁's saved ridge forecasts (branch junhyeok-common, heat_ml/common/runs/<correction>/ridge_<origin>.csv.gz)
with 재민's own masked truth (src/masked/run_masked_eval.py logic, Monday week keys), instead of heat_dl.s4.Masked.
Then:
  1. P@10 / spearman per origin vs blend (S4, reports/masked[/notransfer]/scores_by_origin.csv)
  2. split by overlap with the origins 준혁 used to choose v2_final (heat_ml ORIGINS 2024-10-27, 2025-01-26,
     2025-04-27, 2025-07-27, Sunday keys; level WAPE over their 13-week targets): origins whose 13-week target
     ends before the first selection target week (2024-10-21 Monday) were not seen when v2_final was chosen
Usage: python src/ridge_check/verify_ridge.py <codex_root> <ridge_runs_dir> <out_dir>
"""
import csv, json, math, os, sys
from datetime import date, timedelta
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gt_refine"))
import panel as P

ROOT, RUNS, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
HEAT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
COL = "ridge|base_lag0_aligned+holiday+festival_sens+semester+semester_amp|blend_aligned_level"
H, LAG = 13, P.LAG
SEL_FIRST_TARGET = date(2024, 10, 28)          # first target week (Monday) of 준혁's selection origin 2024-10-27

weeks, dongs, W, _ = P.load_weekly_extended(ROOT, end=None)
keep = P.size_floor(weeks, W)
KD = np.array(dongs)[keep]
mask = P.anomaly_mask(weeks)
ok = np.array([not mask[t] and (t < LAG or not mask[t - LAG]) for t in range(len(weeks))])
widx = {w: i for i, w in enumerate(weeks)}
I_END = widx[P.DATA_END]
TR = P.load_transfers()
with open(os.path.join(HEAT, "data", "processed", "steps", "steps.csv"), encoding="utf-8") as f:   # find_steps.py (2026-12-01)
    TRS = TR + [(date.fromisoformat(r["week"]), r["dong"], r["dong"]) for r in csv.DictReader(f) if r["kind"] != "seasonal"]
TAGS = {"with_transfer": ("", None), "notransfer": ("notransfer", TR), "nosteps": ("nosteps", TRS)}


def lsh(X, rows):
    s = X[rows].sum(0)
    return np.log(s / s.sum())


def scored(o):
    S = [t for t in range(o + 1, o + H + 1) if ok[t]]
    return S if len(S) >= math.ceil(H / 2) else None


def load_run(path):
    d = pd.read_csv(path, dtype={"unit": str}, usecols=["origin", "unit", "week_end", COL])
    d["wk"] = pd.to_datetime(d.week_end).dt.date - timedelta(days=6)
    return d.pivot(index="wk", columns="unit", values=COL)


blend = {}
for tag, (sub, _) in TAGS.items():
    for r in csv.DictReader(open(os.path.join(HEAT, "reports", "masked", sub, "scores_by_origin.csv"), encoding="utf-8")):
        if r["correction"] == "S4" and r["h"] == "13" and r["group"] == "to_2025_08" and r["method"] == "blend":
            blend[(tag, r["origin"])] = (float(r["emerging_P@10"]), float(r["spearman"]))

rows = []
for f in sorted(os.listdir(RUNS)):
    if not f.endswith(".csv.gz"):
        continue
    piv = load_run(os.path.join(RUNS, f))
    o = widx.get(date.fromisoformat(f[6:16]) - timedelta(days=6))
    if o is None or o + H > I_END:
        continue
    S = scored(o)
    if S is None:
        continue
    pred = piv.reindex(index=[weeks[t] for t in S], columns=dongs).to_numpy(dtype=float)
    if np.isnan(pred).any():
        raise ValueError(f"missing ridge forecasts at {weeks[o]}")
    g = (lsh(W, S) - lsh(W, [t - LAG for t in S]))[keep]
    s = pred.sum(0)
    p = (np.log(s / s.sum()) - lsh(W, [t - LAG for t in S]))[keep]
    for tag, (_, ex) in TAGS.items():
        km = np.ones(len(g), bool) if ex is None else ~np.isin(KD, list(P.transfer_affected(weeks, o, H, ex)))
        tt = P.topk(g[km])
        b = blend[(tag, str(weeks[o]))]
        rows.append({"transfer": tag, "origin": str(weeks[o]), "target_end": str(weeks[o + H]),
                     "seen_in_v2_final_choice": weeks[o + H] >= SEL_FIRST_TARGET,
                     "ridge_P@10": round(len(P.topk(p[km]) & tt) / len(tt), 4), "blend_P@10": b[0],   # blend csv has 4 decimals
                     "ridge_spearman": P.spearman(p[km], g[km]), "blend_spearman": b[1]})

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "ridge_rescored_by_origin.csv"), index=False, float_format="%.4f")
summ = {}
for tag in TAGS:
    d = df[df.transfer == tag]
    part = {}
    for name, sel in (("all", d), ("not_seen_in_choice", d[~d.seen_in_v2_final_choice]), ("seen_in_choice", d[d.seen_in_v2_final_choice])):
        diff = sel["ridge_P@10"] - sel["blend_P@10"]
        part[name] = {"origins": int(len(sel)), "ridge_P@10": round(sel["ridge_P@10"].mean(), 4), "blend_P@10": round(sel["blend_P@10"].mean(), 4),
                      "ridge_spearman": round(sel.ridge_spearman.mean(), 4), "blend_spearman": round(sel.blend_spearman.mean(), 4),
                      "P@10_better_equal_worse": [int((diff > 1e-9).sum()), int((diff.abs() <= 1e-9).sum()), int((diff < -1e-9).sum())]}
    summ[tag] = part
json.dump(summ, open(os.path.join(OUT, "ridge_rescored_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(summ, ensure_ascii=False, indent=1))
