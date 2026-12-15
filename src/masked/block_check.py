"""Block check of the masked scores (재현's review, 2026-11-30): weekly origins overlap, so the per-origin
win counts in reports/masked overstate the evidence. Two checks on reports/masked/scores_by_origin.csv:

1. Block win/loss: origins (main group, to_2025_08) are cut by date into consecutive blocks of h weeks
   (block = (origin - first origin) // h weeks). Methods are averaged within a block and compared per block.
2. Moving block bootstrap of the mean difference blend - other over origins, block length h origins,
   circular, 10,000 draws, seed 0. Reports the 95% interval and the share of draws above 0.
Rules only (momentum, change_4w, blend), all origins; every correction. No new data or model runs.
Usage: python src/masked/block_check.py [in_dir] [out_dir]   (defaults reports/masked, reports/masked/blocks)
"""
import csv, json, os, sys
from datetime import date
import numpy as np

HEAT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
IN = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HEAT, "reports", "masked")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(IN, "blocks")
os.makedirs(OUT, exist_ok=True)
rows = [r for r in csv.DictReader(open(os.path.join(IN, "scores_by_origin.csv"), encoding="utf-8")) if r["group"] == "to_2025_08"]
METRICS = ("spearman", "emerging_P@10")
OTHERS = ("momentum", "change_4w")
B, rng = 10000, np.random.default_rng(0)


def table(corr, h, metric):
    by = {}
    for r in rows:
        if r["correction"] == corr and int(r["h"]) == h and r["method"] in ("blend",) + OTHERS:
            by.setdefault(r["origin"], {})[r["method"]] = float(r[metric])
    origins = sorted(o for o in by if len(by[o]) == 3)
    return origins, {m: np.array([by[o][m] for o in origins]) for m in ("blend",) + OTHERS}


def mbb(d, L):
    n = len(d)
    k = int(np.ceil(n / L))
    starts = rng.integers(0, n, size=(B, k))
    idx = (starts[:, :, None] + np.arange(L)) % n
    means = d[idx.reshape(B, -1)[:, :n]].mean(1)
    return [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)], round(float((means > 0).mean()), 3)


summary, out_rows = {}, []
for corr in sorted({r["correction"] for r in rows}):
    for h in (4, 8, 13):
        for metric in METRICS:
            origins, X = table(corr, h, metric)
            d0 = date.fromisoformat(origins[0])
            blk = np.array([(date.fromisoformat(o) - d0).days // 7 // h for o in origins])
            ub = sorted(set(blk))
            res = {"origins": len(origins), "blocks": len(ub), "block_sizes": [int((blk == b).sum()) for b in ub]}
            for m in OTHERS:
                d = X["blend"] - X[m]
                bm = np.array([d[blk == b].mean() for b in ub])
                ci, share = mbb(d, h)
                res[f"blend_vs_{m}"] = {"mean_diff": round(float(d.mean()), 4),
                                        "origin_better_equal_worse": [int((d > 1e-9).sum()), int((abs(d) <= 1e-9).sum()), int((d < -1e-9).sum())],
                                        "block_better_equal_worse": [int((bm > 1e-9).sum()), int((abs(bm) <= 1e-9).sum()), int((bm < -1e-9).sum())],
                                        "block_mean_diffs": [round(float(x), 4) for x in bm],
                                        "bootstrap_95": ci, "bootstrap_share_above_0": share}
                out_rows.append({"correction": corr, "h": h, "metric": metric, "vs": m, "origins": len(origins), "blocks": len(ub),
                                 "mean_diff": res[f"blend_vs_{m}"]["mean_diff"],
                                 "origin_b_e_w": "/".join(map(str, res[f"blend_vs_{m}"]["origin_better_equal_worse"])),
                                 "block_b_e_w": "/".join(map(str, res[f"blend_vs_{m}"]["block_better_equal_worse"])),
                                 "boot_lo": ci[0], "boot_hi": ci[1], "boot_share_gt0": share})
            summary.setdefault(corr, {}).setdefault(str(h), {})[metric] = res
json.dump({"note": __doc__.split("\n\n")[1], "results": summary}, open(os.path.join(OUT, "block_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
with open(os.path.join(OUT, "block_check.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(out_rows[0])); w.writeheader(); w.writerows(out_rows)
for r in out_rows:
    if r["correction"] == "S4":
        print(r)
