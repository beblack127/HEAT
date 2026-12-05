"""Find lasting level steps in single dongs: a dong's Seoul share jumps (or drops) in one week and stays there.
find_transfers.py only catches two neighbours trading the same amount; 강동구 암사1동 (x2.1 in the week of
2025-04-14, no matching drop nearby) was missed and became emerging #1 on the dong page.

Share = dong / Seoul sum of the weekly S4-corrected data (panel.load_weekly_extended C). Step at week t:
  r  = median share t..t+5 / median share t-6..t-1, |log r| >= log(MIN_R)
  r2 = median share t+6..t+11 / the same before, same sign and |log r2| >= log(MIN_R2) (the step lasts;
       at least 3 of those weeks must be in the data)
  mean level before or after >= MIN_LEVEL arrivals per day
Medians, so one-week events and holidays do not count. Per dong, qualifying weeks within 3 weeks of each other are
merged and the week with the largest |log r| is kept.
Labels (the step itself is kept either way):
  seasonal  the same dong had a step in the same direction (ratio >= SEASON_R) 52 weeks earlier or later
            (semester start, baseball season): a yearly pattern, not a data change
  pair      a neighbour (maps/HEAT_system.html outlines, up to two steps apart, data/processed/transfers/adjacency.csv)
            had an opposite step within 2 weeks (a change can spread over two weeks: 우장산동 / 발산1동 2024-04-29)
  anomaly   the 18 weeks read (t-6..t+11) touch a panel.ANOMALIES window
Writes <out_dir>/steps.csv. Default data end: panel.DATA_END (2025-08-25 week). With 'ref' as 3rd argument the data
run to 2025-12 (Seoul source-difference notice period, reading only) and the file is steps_ref_to_2025_12.csv.
Usage: python src/gt_refine/find_steps.py <codex_root> <out_dir> [ref]
"""
import csv, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import panel as P

ROOT, OUT = sys.argv[1], sys.argv[2]
REF = len(sys.argv) > 3 and sys.argv[3] == "ref"
os.makedirs(OUT, exist_ok=True)
K, MIN_R, MIN_R2, MIN_LEVEL, SEASON_R = 6, 1.5, 1.4, 1000.0, 1.25

weeks, dongs, W, C = P.load_weekly_extended(ROOT, end=None if REF else P.DATA_END)
n = len(weeks)
S = C / C.sum(1, keepdims=True)
mask = P.anomaly_mask(weeks)
names = {}
adj = {}
with open(os.path.join(P.HEAT, "data", "processed", "transfers", "adjacency.csv"), encoding="utf-8") as f:
    for r in csv.DictReader(f):
        names[r["dong_a"]], names[r["dong_b"]] = r["name_a"], r["name_b"]
        adj.setdefault(r["dong_a"], set()).add(r["dong_b"]); adj.setdefault(r["dong_b"], set()).add(r["dong_a"])


def ratio(t):
    """(r, r2, ok2) for all dongs at week t; r2 is NaN when fewer than 3 lasting weeks are in the data."""
    if t - K < 0 or t + K > n:
        return None
    b = np.median(S[t - K:t], 0)
    r = np.median(S[t:t + K], 0) / b
    tail = S[t + K:min(n, t + 2 * K)]
    r2 = np.median(tail, 0) / b if len(tail) >= 3 else np.full(len(dongs), np.nan)
    return r, r2


R = {t: ratio(t) for t in range(n)}
lev = lambda a, z: C[max(0, a):min(n, z)].mean(0)
cand = []
for t, v in R.items():
    if v is None:
        continue
    r, r2 = v
    big = (np.abs(np.log(r)) >= np.log(MIN_R)) & (np.sign(np.log(r)) == np.sign(np.log(r2))) & (np.abs(np.log(r2)) >= np.log(MIN_R2))
    big &= np.maximum(lev(t - K, t), lev(t, t + K)) >= MIN_LEVEL
    for j in np.where(big)[0]:
        cand.append((j, t, float(r[j]), float(r2[j])))
best = {}
for j, t, r, r2 in sorted(cand):
    key = next((k for k in best if k[0] == j and abs(k[1] - t) <= 3), None)
    if key is None or abs(np.log(r)) > abs(np.log(best[key][0])):
        if key is not None:
            del best[key]
        best[(j, t)] = (r, r2)

rows = []
for (j, t), (r, r2) in sorted(best.items(), key=lambda x: x[0][1]):
    seas = []
    for s in (t - P.LAG, t + P.LAG):
        v = R.get(s)
        if v is not None and np.sign(np.log(v[0][j])) == np.sign(np.log(r)) and abs(np.log(v[0][j])) >= np.log(SEASON_R):
            seas.append(str(weeks[s]))
    c = dongs[j]
    partners = [dongs[jj] for (jj, tt), (rr, _) in best.items() if abs(tt - t) <= 2 and dongs[jj] in adj.get(c, ())
                and np.sign(np.log(rr)) != np.sign(np.log(r))]
    rows.append({"week": str(weeks[t]), "dong": c, "name": names.get(c, ""), "ratio": round(r, 2), "ratio_lasting": round(r2, 2),
                 "level_before": round(float(lev(t - K, t)[j])), "level_after": round(float(lev(t, t + K)[j])),
                 "seasonal_weeks": ";".join(seas), "pair_with": ";".join(f"{d} {names.get(d, '')}" for d in partners),
                 "touches_anomaly": int(mask[max(0, t - K):min(n, t + 2 * K)].any()),
                 "after_data_end": int(weeks[t] > P.DATA_END),
                 "kind": "seasonal" if seas else ("pair" if partners else "single")})
name = "steps_ref_to_2025_12.csv" if REF else "steps.csv"
with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
from collections import Counter
print(len(rows), "steps;", Counter(r["kind"] for r in rows))
for r in rows:
    if r["kind"] != "seasonal":
        print(r["week"], r["name"], r["ratio"], r["ratio_lasting"], r["level_before"], "->", r["level_after"], r["kind"], r["pair_with"], "A" if r["touches_anomaly"] else "")
