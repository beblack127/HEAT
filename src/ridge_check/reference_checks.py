"""Reference checks for the dong page ranking (2026-11-30). Uses 2025-09..12 data, which the team keeps out of
evaluation (Seoul source-difference notice): results here are for reading only, never for choosing.

1. Site origin (week of 2025-08-25): blend and 준혁 ridge emerging scores (site JSON on junhyeok-common) against
   the share change Nov 2025 vs Nov 2024 (the only weeks of the 13-week target whose year-earlier week is clean).
2. Weekly share of selected dongs (암사1동, 고척1동, 고덕2동, 화곡8동).
3. Lasting share steps (median of 6 weeks after / 6 weeks before > 1.6 or < 1/1.6, mean > 1,500/day) by week.
Usage: python src/ridge_check/reference_checks.py <codex_root> <site_dongs_json> <out_dir>
"""
import json, os, sys
from collections import Counter
from datetime import date
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gt_refine"))
import panel as P

ROOT, SITE, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
weeks, dongs, W, _ = P.load_weekly_extended(ROOT, end=None)
ix = {w: i for i, w in enumerate(weeks)}
S = W / W.sum(1, keepdims=True)
D = json.load(open(SITE, encoding="utf-8"))["dongs"]
res = {}

codes = [c for c, v in D.items() if c in dongs and (v.get("emerging") or {}).get("rank")
         and (((v.get("models") or {}).get("junhyeok_ridge") or {}).get("emerging") or {}).get("rank")]
nov = [ix[date(2025, 11, 3)] + k for k in range(4)]
lsh = lambda rows: np.log(W[rows].sum(0) / W[rows].sum())
g = (lsh(nov) - lsh([t - P.LAG for t in nov]))[[dongs.index(c) for c in codes]]
b = np.array([D[c]["emerging"]["score"] for c in codes])
r = np.array([D[c]["models"]["junhyeok_ridge"]["emerging"]["score"] for c in codes])
tt = P.topk(g)
order = {codes[i]: k + 1 for k, i in enumerate(np.argsort(-g))}
res["site_origin_vs_nov2025"] = {
    "dongs": len(codes),
    "ridge": {"P@10": round(len(P.topk(r) & tt) / len(tt), 3), "spearman": round(P.spearman(r, g), 3)},
    "blend": {"P@10": round(len(P.topk(b) & tt) / len(tt), 3), "spearman": round(P.spearman(b, g), 3)},
    "actual_rank": {D[c]["name"]: order[c] for c in ("11740570", "11530720", "11710670", "11740560", "11500593")},
    "ridge_top10": [D[c]["name"] for c in sorted(codes, key=lambda c: D[c]["models"]["junhyeok_ridge"]["emerging"]["rank"])[:10]],
}
res["weekly_share_permille"] = {D[c]["name"]: {str(w): round(float(S[i, dongs.index(c)] * 1000), 2) for i, w in enumerate(weeks)
                                               if w >= date(2025, 3, 3)}
                                for c in ("11740570", "11530720", "11740560", "11500593")}
med = lambda a, z: np.median(S[a:z], 0)
steps = []
for t in range(8, len(weeks) - 8):
    q = med(t, t + 6) / med(t - 6, t)
    for j in np.where((q > 1.6) | (q < 1 / 1.6))[0]:
        if W[t - 6:t + 6, j].mean() > 1500:
            steps.append((str(weeks[t]), dongs[j], round(float(q[j]), 2)))
res["steps_by_week"] = dict(sorted(Counter(s[0] for s in steps).items()))
res["steps_2025_04_14_and_09"] = [s for s in steps if s[0] in ("2025-04-14", "2025-09-01")]
json.dump(res, open(os.path.join(OUT, "reference_checks.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps({k: res[k] for k in ("site_origin_vs_nov2025", "steps_2025_04_14_and_09")}, ensure_ascii=False, indent=1))
