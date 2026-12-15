"""Raise the top-10% hit rate (emerging P@10) directly.

Methods (features known at the origin; z-scored per origin):
  F = recent 4- and 13-week change, base step over 4 and 13 weeks (reports/boost), 13- and 26-week share slope,
      log size, 26-week volatility
  blend      4-week change + 0.25 x base step (reports/boost; no fitting)
  linear     least squares on F (target z-scored per origin)
  logistic   logistic regression for 'in the true top 10%' on F, ranked by probability
  tail       least squares on F with weight 5 for rows whose true change is in the top 20% (training only)
  two-stage  candidates = blend top 25%; inside them, a logistic model trained only on candidate rows
             re-orders; the rest keep the blend order
  rank-avg   mean rank of blend, linear and logistic
Every fitted model is refit at each origin on earlier origins whose target window has ended (o' + h <= o).
Evaluation:
  dev   walk-forward origins before the test period (with >= 10 earlier training origins, target windows ending by 2025-04-28;
        targets use the day-level S4-corrected series, so anomaly windows enter in corrected form)
  test  origins from 2025-04-28 with clean future (as in earlier reports)
Data: 20-39, purposes 4+5+7, data to 2025-08-31, day-level S4, size floor (318 dongs).
Usage: python src/boost/run_topk.py <codex_root> <out_dir> [nosize]
"""
import csv, json, os, sys, warnings
import numpy as np
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gt_refine"))
import panel as P

ROOT, OUT = sys.argv[1], sys.argv[2]
NOSIZE = len(sys.argv) > 3 and sys.argv[3] == "nosize"   # drop log size and volatility (their sign flipped between periods)
TAG = "_nosize" if NOSIZE else ""
os.makedirs(OUT, exist_ok=True)
LAG = P.LAG
weeks, dongs, W, C = P.load_weekly_extended(ROOT)
n, N = W.shape
anom = P.anomaly_mask(weeks)
keep = P.size_floor(weeks, W)
widx = {str(w): i for i, w in enumerate(weeks)}
T0 = widx["2025-04-28"]
ls = np.log(C / C.sum(1, keepdims=True))
O_MIN = 12 + LAG               # first origin with 13 weeks of year-over-year history


def lshare(i0, i1):
    s = C[i0:i1 + 1].sum(0)
    return np.log(s / s.sum())


def slope(Y):
    t = np.arange(len(Y)) - (len(Y) - 1) / 2
    return (t[:, None] * (Y - Y.mean(0))).sum(0) / (t ** 2).sum()


def zc(X):
    return (X - X.mean(0)) / X.std(0)


def feats(o, h):
    lB = lshare(o + 1 - LAG, o + h - LAG)
    yo4, ly4 = lshare(o - 3, o) - lshare(o - 3 - LAG, o - LAG), lshare(o - 3 - LAG, o - LAG)
    yo13, ly13 = lshare(o - 12, o) - lshare(o - 12 - LAG, o - LAG), lshare(o - 12 - LAG, o - LAG)
    X = np.c_[yo4, yo13, ly4 - lB, ly13 - lB, slope(ls[o - 12:o + 1]), slope(ls[o - 25:o + 1]),
              np.log(C[o - 12:o + 1].mean(0)), ls[o - 25:o + 1].std(0)][keep]
    blend = X[:, 0] + 0.25 * X[:, 2]
    if NOSIZE:
        X = X[:, :6]
    return zc(X), blend


def truth(o, h):
    return (lshare(o + 1, o + h) - lshare(o + 1 - LAG, o + h - LAG))[keep]


def rankpct(v):
    return P.rank(v) / (len(v) - 1)


def evaluate(pred, g):
    tt = P.topk(g)
    return [P.spearman(pred, g), len(P.topk(pred) & tt) / len(tt), len(P.topk(pred, 0.2) & tt) / len(tt)]


METHODS = ["blend", "linear", "logistic", "tail", "two-stage", "rank-avg"]
rows = []
summary = {}
for h in (4, 8, 13):
    origins = list(range(O_MIN, n - h))
    FX = {o: feats(o, h) for o in origins}
    G = {o: truth(o, h) for o in origins}
    dev = [o for o in range(O_MIN + h + 10, T0 - h + 1)]   # at least 10 training origins
    test = [o for o in range(T0, n - h) if not anom[o + 1:o + 1 + h].any()]
    for split, ors in (("dev", dev), ("test", test)):
        for o in ors:
            tr = [p for p in origins if p + h <= o]
            Xtr = np.vstack([FX[p][0] for p in tr])
            gtr = [G[p] for p in tr]
            ytr = np.concatenate([zc(g[:, None])[:, 0] for g in gtr])
            ctr = np.concatenate([np.isin(np.arange(len(g)), list(P.topk(g))) for g in gtr]).astype(int)
            wtr = np.concatenate([np.where(np.isin(np.arange(len(g)), list(P.topk(g, 0.2))), 5.0, 1.0) for g in gtr])
            X, blend = FX[o]
            pr = {"blend": blend}
            b = np.linalg.lstsq(Xtr, ytr, rcond=None)[0]; pr["linear"] = X @ b
            lr = LogisticRegression(C=1.0, max_iter=2000).fit(Xtr, ctr); pr["logistic"] = lr.predict_proba(X)[:, 1]
            sw = np.sqrt(wtr)
            bt = np.linalg.lstsq(Xtr * sw[:, None], ytr * sw, rcond=None)[0]; pr["tail"] = X @ bt
            # two-stage
            cand_tr = np.concatenate([np.isin(np.arange(len(G[p])), list(P.topk(FX[p][1], 0.25))) for p in tr])
            lr2 = LogisticRegression(C=1.0, max_iter=2000).fit(Xtr[cand_tr], ctr[cand_tr])
            cand = np.isin(np.arange(len(blend)), list(P.topk(blend, 0.25)))
            two = rankpct(blend) - 10.0                          # non-candidates below all candidates
            two[cand] = lr2.predict_proba(X[cand])[:, 1]
            pr["two-stage"] = two
            pr["rank-avg"] = (rankpct(pr["blend"]) + rankpct(pr["linear"]) + rankpct(pr["logistic"])) / 3
            g = G[o]
            for m in METHODS:
                s = evaluate(pr[m], g)
                rows.append({"h": h, "split": split, "origin": str(weeks[o]), "method": m, "spearman": s[0], "emerging_P@10": s[1], "top10_in_top20": s[2]})
    summary[h] = {}
    for split in ("dev", "test"):
        rs = [r for r in rows if r["h"] == h and r["split"] == split]
        summary[h][split] = {"origins": len({r["origin"] for r in rs}),
                             **{m: {k: round(float(np.mean([r[k] for r in rs if r["method"] == m])), 3) for k in ("emerging_P@10", "top10_in_top20", "spearman")}
                                for m in METHODS}}
        base = {r["origin"]: r["emerging_P@10"] for r in rs if r["method"] == "blend"}
        summary[h][split]["P@10_vs_blend_better_equal_worse"] = {
            m: [sum(r["emerging_P@10"] > base[r["origin"]] + 1e-9 for r in rs if r["method"] == m),
                sum(abs(r["emerging_P@10"] - base[r["origin"]]) <= 1e-9 for r in rs if r["method"] == m),
                sum(r["emerging_P@10"] < base[r["origin"]] - 1e-9 for r in rs if r["method"] == m)] for m in METHODS if m != "blend"}
with open(os.path.join(OUT, f"topk_scores_by_origin{TAG}.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
    for r in rows:
        w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
json.dump(summary, open(os.path.join(OUT, f"topk_summary{TAG}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
for h, d in summary.items():
    for split in ("dev", "test"):
        print("h", h, split, d[split]["origins"])
        for m in METHODS:
            print("   %-10s" % m, d[split][m], d[split]["P@10_vs_blend_better_equal_worse"].get(m, ""))
