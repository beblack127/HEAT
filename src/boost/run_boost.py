"""Raise the emerging-dong score with information already in the visit series.

Target (window h): g = log Seoul share of weeks o+1..o+h - log share of the same weeks a year earlier (sB).
sB is known at the origin. Rules compared (all known at the origin):
  yoy_k     change over the last k weeks vs a year earlier  (k = 4 is the current best, "change_4w")
  level_k   log share of the last k weeks - log sB          (assumes the current share simply persists)
  blend     yoy_k + a * base_step_k, base_step_k = level_k - yoy_k
            = log share of the same k weeks a year earlier - log sB (how last year moved from these weeks
            into the target weeks: a base effect). a = 0 -> yoy_k, a = 1 -> level_k
  shrunk    any rule x 1 / (1 + lam * s_j^2), s_j = std of the dong's weekly year-over-year log share change
            over the past (up to) 52 weeks (noisy dongs pulled toward 0)
k, a and lam are chosen on training origins only (target windows ending by 2025-04-28), by mean rank
correlation, then applied unchanged at the test origins (from 2025-04-28, clean future).
Data as in reports/neighbors: 20-39, purposes 4+5+7, data to 2025-08-31, day-level S4, size floor (318 dongs).
Usage: python src/boost/run_boost.py <codex_root> <out_dir>
"""
import csv, itertools, json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gt_refine"))
import panel as P

ROOT, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
LAG = P.LAG
weeks, dongs, W, C = P.load_weekly_extended(ROOT)
n, N = W.shape
anom = P.anomaly_mask(weeks)
keep = P.size_floor(weeks, W)
widx = {str(w): i for i, w in enumerate(weeks)}
T0 = widx["2025-04-28"]
ls = np.log(C / C.sum(1, keepdims=True))
yoy_w = np.full((n, N), np.nan); yoy_w[LAG:] = ls[LAG:] - ls[:-LAG]
O_MIN = 12 + LAG               # first origin with 13 weeks of year-over-year history


def lshare(i0, i1):
    s = C[i0:i1 + 1].sum(0)
    return np.log(s / s.sum())


def parts(o, h, k):
    lB = lshare(o + 1 - LAG, o + h - LAG)
    now, ly = lshare(o - k + 1, o), lshare(o - k + 1 - LAG, o - LAG)
    noise = np.nanstd(yoy_w[max(LAG, o - 51):o + 1], axis=0)   # up to 52 weeks
    return (now - ly)[keep], (ly - lB)[keep], noise[keep] ** 2, lB[keep]


def truth(o, h):
    return (lshare(o + 1, o + h) - lshare(o + 1 - LAG, o + h - LAG))[keep]


def score(pred, g):
    tt = P.topk(g)
    return P.spearman(pred, g), len(P.topk(pred) & tt) / len(tt), len(P.topk(pred, 0.2) & tt) / len(tt)


KS = [1, 2, 3, 4, 6, 8, 13]
AS = [0, 0.25, 0.5, 0.75, 1.0]
LAMS = [0, 1, 3, 10, 30, 100]
cache = {}


def P_(o, h, k):
    if (o, h, k) not in cache:
        cache[(o, h, k)] = parts(o, h, k)
    return cache[(o, h, k)]


def rule(o, h, k, a, lam):
    yo, bs, s2, _ = P_(o, h, k)
    return (yo + a * bs) / (1 + lam * s2)


out = {"by_h": {}}
rows = []
for h in (4, 8, 13):
    train = [o for o in range(O_MIN, T0 - h + 1)]
    tests = [o for o in range(T0, n - h) if not anom[o + 1:o + 1 + h].any()]
    G_tr = {o: truth(o, h) for o in train}
    G_te = {o: truth(o, h) for o in tests}
    grid = {}
    for k, a, lam in itertools.product(KS, AS, LAMS):
        grid[(k, a, lam)] = float(np.mean([P.spearman(rule(o, h, k, a, lam), G_tr[o]) for o in train]))
    best = max(grid, key=grid.get)
    best_noshrink = max((g for g in grid if g[2] == 0), key=grid.get)
    best_yoy = max((g for g in grid if g[1] == 0 and g[2] == 0), key=grid.get)
    cands = {"change_4w (yoy_4)": (4, 0, 0), "level_4 (current share persists)": (4, 1.0, 0),
             f"best yoy window (k={best_yoy[0]})": best_yoy,
             f"blend (k={best_noshrink[0]}, a={best_noshrink[1]})": best_noshrink,
             f"blend + shrink (k={best[0]}, a={best[1]}, lam={best[2]})": best}
    res = {}
    for name, (k, a, lam) in cands.items():
        tr = np.array([score(rule(o, h, k, a, lam), G_tr[o]) for o in train])
        te = np.array([score(rule(o, h, k, a, lam), G_te[o]) for o in tests])
        res[name] = {"train_spearman": round(float(tr[:, 0].mean()), 3), "train_P@10": round(float(tr[:, 1].mean()), 3),
                     "test_spearman": round(float(te[:, 0].mean()), 3), "test_P@10": round(float(te[:, 1].mean()), 3),
                     "test_top10_in_top20": round(float(te[:, 2].mean()), 3),
                     "test_P@10_by_origin": [round(float(x), 3) for x in te[:, 1]]}
        for o, s in zip(tests, te):
            rows.append({"h": h, "origin": str(weeks[o]), "rule": name, "spearman": s[0], "emerging_P@10": s[1], "top10_in_top20": s[2]})
    # how the training score moves with a (k=4, lam=0) and with lam (best k, a)
    out["by_h"][h] = {"train_origins": len(train), "train_range": [str(weeks[train[0]]), str(weeks[train[-1]])],
                      "test_origins": len(tests), "rules": res,
                      "train_spearman_vs_a_k4": {a: round(grid[(4, a, 0)], 3) for a in AS},
                      "train_spearman_vs_lam_best": {lam: round(grid[(best[0], best[1], lam)], 3) for lam in LAMS}}
json.dump(out, open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
with open(os.path.join(OUT, "scores_by_origin.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
    for r in rows:
        w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
print(json.dumps(out, ensure_ascii=False, indent=1))

# ---------- stacking: recent changes + base-year shape, linear, refit at each test origin ----------
# base_center = log sB - mean(log share of the 13 weeks before and the 13 weeks after the target weeks,
# a year earlier). All of last year is known at the origin. Negative = last year's target weeks were a dip.
def stack_feats(o, h):
    yo4, bs4, _, lB = P_(o, h, 4)
    yo13, bs13, _, _ = P_(o, h, 13)
    pre = lshare(o + 1 - LAG - 13, o - LAG)[keep]
    post = lshare(o + h + 1 - LAG, o + h + 13 - LAG)[keep]
    X = np.c_[yo4, yo13, bs4, bs13, lB - 0.5 * (pre + post)]
    return (X - X.mean(0)) / X.std(0)


SETS = {"yoy4 + yoy13": [0, 1], "+ base step (4, 13)": [0, 1, 2, 3], "+ base step + base centre": [0, 1, 2, 3, 4]}
zt = lambda v: (v - v.mean()) / v.std()
stack = {}
for h in (4, 8, 13):
    tests = [o for o in range(T0, n - h) if not anom[o + 1:o + 1 + h].any()]
    FX = {o: stack_feats(o, h) for o in range(O_MIN, n - h) if o + h + 13 - LAG < n}
    res = {}
    for name, cols in SETS.items():
        sc, coefs = [], []
        for o in tests:
            tr = [p for p in FX if p + h <= o]
            b = np.linalg.lstsq(np.vstack([FX[p][:, cols] for p in tr]), np.concatenate([zt(truth(p, h)) for p in tr]), rcond=None)[0]
            coefs.append(b)
            sc.append(score(FX[o][:, cols] @ b, truth(o, h)))
        sc = np.array(sc)
        res[name] = {"test_spearman": round(float(sc[:, 0].mean()), 3), "test_P@10": round(float(sc[:, 1].mean()), 3),
                     "test_top10_in_top20": round(float(sc[:, 2].mean()), 3), "coef_mean": np.round(np.mean(coefs, 0), 3).tolist()}
        for o, s in zip(tests, sc):
            rows.append({"h": h, "origin": str(weeks[o]), "rule": "stack: " + name, "spearman": s[0], "emerging_P@10": s[1], "top10_in_top20": s[2]})
    stack[h] = res
out["stack"] = stack
json.dump(out, open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
with open(os.path.join(OUT, "scores_by_origin.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
    for r in rows:
        w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
print(json.dumps(stack, ensure_ascii=False, indent=1))
