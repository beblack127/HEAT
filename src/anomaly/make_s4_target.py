"""Write the heat_ml target table with day-level S4 anomaly correction (for 준혁·경호's models).

Input : heat_ml/target_2023_2025.csv from the junhyeok branch (unit, week_end, y, n_days, seoul_y; weeks end
        on Sunday; 426 units; 2023-01-08 .. 2025-12-28)
        재민's daily files (panel.load_daily: 20-39, purposes 4+5+7, raw dong codes, to 2025-08-31)
Method: panel.correct_s4_daily on the daily files (three anomaly windows, per-dong factor pulled halfway to the
        Seoul factor in logs). For each unit and Sunday-ending week, ratio = raw sum / corrected sum over the
        unit's member dongs and the week's days; y_s4 = y / ratio. seoul_y is divided by the same ratio over all
        dongs in the daily files. Units are mapped as in src/gt/common.py (신설동·용두동 -> 용신동 11230536,
        일원2동 11680740 -> 개포3동 11680675). Weeks with no anomaly day keep ratio 1. Units missing from the
        daily files (용신동 11230536, 개포3동 11680675: their codes change mid-period, so panel.load_daily drops
        them) get the Seoul-wide ratio of the week (rule S2).
Output: y and seoul_y are the corrected values (drop-in for heat_ml); y_raw, seoul_y_raw, s4_ratio keep the
        originals; flag_source_2025_09 = 1 for weeks ending on or after 2025-09-07 (Seoul notice: source-level
        difference from 2025-09; rows are kept so the file stays a drop-in, use the flag to exclude them).
Usage: python src/anomaly/make_s4_target.py <codex_root> <heat_ml_target_csv> <out_csv>
"""
import csv, os, sys
from datetime import date, timedelta
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gt_refine"))
import panel as P

ROOT, SRC, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
MERGE = {"11230515": "11230536", "11230533": "11230536", "11680740": "11680675"}
dates, dongs, Y, _ = P.load_daily(ROOT)
Yc = P.correct_s4_daily(dates, Y)
didx = {d: i for i, d in enumerate(dates)}
unit_of = np.array([MERGE.get(c, c) for c in dongs])
units = sorted(set(unit_of))
M = (unit_of[:, None] == np.array(units)[None, :]).astype(float)          # dong x unit
U_raw, U_cor = Y @ M, Yc @ M                                               # day x unit
S_raw, S_cor = Y.sum(1), Yc.sum(1)
uix = {u: k for k, u in enumerate(units)}

rows = list(csv.DictReader(open(SRC, encoding="utf-8-sig")))
out, checks, changed, missing = [], [], 0, set()
for r in rows:
    we = date.fromisoformat(r["week_end"])
    days = [didx[we - timedelta(days=k)] for k in range(7) if we - timedelta(days=k) in didx]
    ratio, sratio = 1.0, 1.0
    if len(days) == 7:
        sratio = S_raw[days].sum() / S_cor[days].sum()
        if r["unit"] in uix:
            k = uix[r["unit"]]
            ratio = U_raw[days, k].sum() / U_cor[days, k].sum()
            checks.append(float(r["y"]) / (U_raw[days, k].sum() / 7))
        else:                       # unit absent from the daily files (code changed mid-period): Seoul factor
            missing.add(r["unit"])
            ratio = sratio
    y, sy = float(r["y"]), float(r["seoul_y"])
    changed += abs(ratio - 1) > 1e-9
    out.append({"unit": r["unit"], "week_end": r["week_end"], "y": y / ratio, "n_days": r["n_days"], "seoul_y": sy / sratio,
                "y_raw": y, "seoul_y_raw": sy, "s4_ratio": ratio, "flag_source_2025_09": int(we >= date(2025, 9, 7))})
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader()
    for r in out:
        w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})
chk = np.array(checks)
print(f"rows {len(out)}, units {len({r['unit'] for r in out})}, rows corrected {changed}, units not in daily files {sorted(missing)}")
print(f"check heat_ml y / 재민 raw weekly mean: median {np.median(chk):.6f}, p1 {np.percentile(chk, 1):.6f}, p99 {np.percentile(chk, 99):.6f}, n {len(chk)}")
rat = np.array([r["s4_ratio"] for r in out if r["s4_ratio"] != 1.0])
print(f"ratio among corrected rows: median {np.median(rat):.3f}, p10 {np.percentile(rat, 10):.3f}, p90 {np.percentile(rat, 90):.3f}")
for wk in ("2024-08-04", "2024-08-11", "2024-11-03", "2025-01-05", "2025-01-26", "2025-03-02", "2025-05-04"):
    rs = [r for r in out if r["week_end"] == wk]
    if rs:
        print(wk, "seoul ratio %.3f" % (rs[0]["seoul_y_raw"] / rs[0]["seoul_y"]), "unit ratio median %.3f" % np.median([r["s4_ratio"] for r in rs]))
