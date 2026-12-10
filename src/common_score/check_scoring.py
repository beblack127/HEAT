"""Check scoring.Scorer: Seoul-wide numbers match the team's (P@10 ridge 0.5423 / blend 0.5165, e13 baseline_v2 0.0505,
fill_lastyear) and the type rows add up to the Seoul-wide rows.

  python src/common_score/check_scoring.py --jc <junhyeok-common> --peaks B_peaks_explained.csv \
      --source diagnose_source_change.json --types cause_types_by_origin.csv
"""
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common_score.scoring import Scorer, by_type_table

ap = argparse.ArgumentParser()
for k in ("jc", "peaks", "source", "types"):
    ap.add_argument(f"--{k}", required=True)
A = ap.parse_args()
S = Scorer(A.jc, A.peaks, A.source)
from heat_ml.common.score_rule import COND

R = S.load_dir(S.jc / "heat_ml/common/runs/s4_lag_fill_lastyear", col=COND + "|blend_aligned_level")
T = pd.read_csv(A.types, dtype={"unit": str}).rename(columns={"ctype": "type"})
em = S.score_emerging({"ridge v2_final": R}, "fill_lastyear", types=T)
lv = S.score_level({"ridge v2_final": R}, "fill_lastyear", types=T)
ea, la = em[em.type.eq("all")], lv[lv.type.eq("all")]
p10 = ea.groupby("candidate")["P@10_clean"].mean().round(4); e13 = la.groupby("candidate")["e13_median"].mean().round(4)
t = em[em.type.ne("all")].groupby(["origin", "candidate"])[["hits", "true_top", "n_clean"]].sum()
al = ea.set_index(["origin", "candidate"]).reindex(t.index)
tl = lv[lv.type.ne("all")].groupby(["origin", "candidate"]).n_dongs.sum()
checks = {
    "P@10 ridge 0.5423": p10["ridge v2_final"] == 0.5423, "P@10 blend 0.5165": p10["blend"] == 0.5165,
    "e13 baseline_v2 0.0505": e13["baseline_v2"] == 0.0505,
    "type true_top sums to Seoul-wide top 10%": bool((t.true_top == (al.n_clean * 0.1).round().astype(int)).all()),
    "type hits / true_top = P@10": bool(np.allclose(t.hits / t.true_top, al["P@10_clean"])),
    "type dong counts sum to clean set (emerging)": bool((t.n_clean == al.n_clean).all()),
    "type dong counts sum to clean set (level)": bool((tl == la.set_index(["origin", "candidate"]).n_dongs.reindex(tl.index)).all()),
}
for k, v in checks.items():
    print(("OK   " if v else "FAIL ") + k)
B = by_type_table(em, lv)
print(B["emerging"].round(4).to_string()); print(B["level"].round(4).to_string())
sys.exit(0 if all(checks.values()) else 1)
