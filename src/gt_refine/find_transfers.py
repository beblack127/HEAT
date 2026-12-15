"""Find count transfers between neighbouring dongs: one dong jumps and a neighbour drops by about the same amount
in the same week, while their sum stays flat. That is a change in how the source assigns arrivals to dongs, not a
change in visits (example: 마포구 염리동 +4,500 / 신수동 -4,500 per day from 2025-06, sum unchanged).

Neighbours: dong boundaries from maps/HEAT_system.html (simplified vuski/admdongkor polygons); two dongs touch when
their outlines come within NEAR_M metres. Pairs are checked up to two steps apart (touching, or both touching a
third dong), because the first case found (염리동 / 신수동) is two steps apart: 대흥동 lies between them.
Shift at week t for neighbours a, b (median of 6 weeks before vs 6 weeks after, weekly S4-corrected data, no anomaly
week in the 12 weeks; medians so a one-week event does not count): a rises and b falls,
  min(|da|, |db|) >= MIN_ABS per day and >= MIN_REL of that dong's level before,
  |da + db| <= CANCEL x min(|da|, |db|)  (the pair's sum barely moves),
and the same holds for weeks t+6..t+11 when they are in the data and outside anomaly windows (the shift lasts).
Shifts inside an anomaly window are checked by comparing the 6 weeks before the window with the 6 weeks after it
(reported at the first week after the window).
Per pair, consecutive qualifying weeks are merged and the week with the largest min(|da|, |db|) is kept.
Writes <out_dir>/adjacency.csv and <out_dir>/transfers.csv. Data to 2025-08-31 (panel.DATA_END), no 2026 data.
Usage: python src/gt_refine/find_transfers.py <codex_root> <out_dir>
"""
import csv, json, math, os, re, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import panel as P

ROOT, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
NEAR_M, MIN_ABS, MIN_REL, CANCEL, K = 30.0, 300.0, 0.25, 0.25, 6

# ---- neighbours from the map outlines ----
src = open(os.path.join(P.HEAT, "maps", "HEAT_system.html"), encoding="utf-8").read()
feats = json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>', src, re.S).group(1))["dongs"]["features"]
def rings(g):
    polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
    return np.vstack([np.array(r) for p in polys for r in p])
pts = {f["properties"]["dong_code8"]: rings(f["geometry"]) for f in feats}
gname = {f["properties"]["dong_code8"]: f["properties"]["gu"] + " " + f["properties"]["dong_name"] for f in feats}
lat0 = 37.55
to_m = lambda a: np.c_[a[:, 0] * 111320 * math.cos(math.radians(lat0)), a[:, 1] * 110540]
M = {c: to_m(a) for c, a in pts.items()}
box = {c: (a.min(0) - NEAR_M, a.max(0) + NEAR_M) for c, a in M.items()}
codes = sorted(M)
adj = set()
for i, a in enumerate(codes):
    for b in codes[i + 1:]:
        (alo, ahi), (blo, bhi) = box[a], box[b]
        if (alo > bhi).any() or (blo > ahi).any():
            continue
        A, B = M[a], M[b]
        dmin = min(np.sqrt(((A[k:k + 400, None, :] - B[None, :, :]) ** 2).sum(-1)).min() for k in range(0, len(A), 400))
        if dmin <= NEAR_M:
            adj.add((a, b))
nb = {c: set() for c in codes}
for a, b in adj:
    nb[a].add(b); nb[b].add(a)
pairs = {(a, b): 1 for a, b in adj}
for c in codes:
    for a in nb[c]:
        for b in nb[c]:
            if a < b and (a, b) not in pairs:
                pairs[(a, b)] = 2
with open(os.path.join(OUT, "adjacency.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["dong_a", "dong_b", "name_a", "name_b", "steps"])
    for (a, b), k in sorted(pairs.items()):
        w.writerow([a, b, gname[a], gname[b], k])

# ---- shifts ----
weeks, dongs, W, C = P.load_weekly_extended(ROOT)
anom = P.anomaly_mask(weeks)
ix = {c: j for j, c in enumerate(dongs)}
WIN, s = [], None                           # anomaly windows as (first week, last week) indices
for i, v in enumerate(list(anom) + [False]):
    if v and s is None:
        s = i
    if not v and s is not None:
        WIN.append((s, i - 1)); s = None
found = []
for (a, b), steps in sorted(pairs.items()):
    if a not in ix or b not in ix:
        continue
    ya, yb = C[:, ix[a]], C[:, ix[b]]
    cand = []
    def check(t, bs, as_):
        """bs, as_: first week of the 6 weeks before and after; t: week reported."""
        if bs < 0 or as_ + K > len(weeks) or anom[bs:bs + K].any() or anom[as_:as_ + K].any():
            return
        a0, b0 = np.median(ya[bs:bs + K]), np.median(yb[bs:bs + K])
        def holds(a1, b1):
            da, db = a1 - a0, b1 - b0
            m = min(abs(da), abs(db))
            return da * db < 0 and m >= MIN_ABS and min(abs(da) / a0, abs(db) / b0) >= MIN_REL and abs(da + db) <= CANCEL * m
        a1, b1 = np.median(ya[as_:as_ + K]), np.median(yb[as_:as_ + K])
        da, db = a1 - a0, b1 - b0
        up, dn = (a, b) if da > 0 else (b, a)
        m = min(abs(da), abs(db))
        ls = as_ + K
        later = ls + K <= len(weeks) and not anom[ls:ls + K].any()   # the shift must last: check the next 6 weeks too
        if holds(a1, b1) and (not later or holds(np.median(ya[ls:ls + K]), np.median(yb[ls:ls + K]))):
            cand.append((t, up, dn, m, da if up == a else db, db if up == a else da, (a0 + b0), (a1 + b1)))
    for t in range(K, len(weeks) - K + 1):
        if not anom[t - K:t + K].any():
            check(t, t - K, t)
    for s, e in WIN:                       # shifts hidden inside an anomaly window: 6 weeks before it vs 6 weeks after it
        check(e + 1, s - K, e + 1)
    cand.sort(key=lambda x: x[0])
    # merge consecutive weeks, keep the strongest
    groups, cur = [], []
    for c in cand:
        if cur and c[0] - cur[-1][0] > 1:
            groups.append(cur); cur = []
        cur.append(c)
    if cur:
        groups.append(cur)
    for g in groups:
        t, up, dn, m, dup, ddn, s0, s1 = max(g, key=lambda x: x[3])
        found.append({"week": str(weeks[t]), "dong_up": up, "name_up": gname[up], "dong_down": dn, "name_down": gname[dn],
                      "change_up": round(float(dup)), "change_down": round(float(ddn)),
                      "pair_sum_before": round(float(s0)), "pair_sum_after": round(float(s1)), "weeks_qualifying": len(g), "steps_apart": steps})
found.sort(key=lambda r: r["week"])
print(f"touching pairs {len(adj)} (mean {2 * len(adj) / len(codes):.1f} per dong), pairs checked {len(pairs)}; transfers found {len(found)}")
if not found:
    sys.exit(0)
# clear = the dong that rose matches only one dong that fell in that week, and the reverse; otherwise the source is unclear
for r in found:
    r["clear"] = int(sum(x["week"] == r["week"] and (x["dong_up"] == r["dong_up"] or x["dong_down"] == r["dong_down"]) for x in found) == 1)
with open(os.path.join(OUT, "transfers.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(found[0])); w.writeheader(); w.writerows(found)
for r in found:
    print(r["week"], r["name_up"], r["change_up"], "<-", r["name_down"], r["change_down"], "sum", r["pair_sum_before"], "->", r["pair_sum_after"],
          "weeks", r["weeks_qualifying"], "steps", r["steps_apart"], "clear", r["clear"])
