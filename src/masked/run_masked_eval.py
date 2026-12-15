"""Masked scoring (재현's proposal, 2026-11-29): keep every forecast origin and drop only the anomalous weeks
from the score, instead of dropping whole origins whose 13-week future touches an anomaly window.

Truth for origin o, horizon h (emerging target):
  S = weeks o+1..o+h that are clean and whose week a year earlier is also clean (panel.ANOMALIES, week keys)
  g = log Seoul share over S - log Seoul share over the same weeks a year earlier, on RAW data
  The origin is scored only if |S| >= ceil(h/2). Raw and corrected data give the same g on clean weeks, so the
  truth does not depend on the correction; the correction only changes the inputs (history at the origin).
Inputs (known at the origin, from the corrected series): 4- and 13-week change, base step over 4 and 13 weeks,
13- and 26-week share slope (no size or volatility, reports/boost/REPORT_topk).
Methods: momentum (13-week change), change_4w, blend (change_4w + 0.25 x base step, a fixed from
reports/boost), linear and logistic (refit at each origin on earlier origins whose masked target has ended,
at least 10 of them).
Corrections of the input history: none, midterm /1.52 (days 2024-08-01..10-31 only), per-dong factor,
S4 (per-dong factor pulled halfway to Seoul). All day-level.
Origin groups: 'to_2025_08' = target window ends by the week of 2025-08-25 (main result);
'touches_2025_09' = target window reaches 2025-09..12 (Seoul source-difference notice; reported separately).
Data: 20-39, purposes 4+5+7, size floor (318 dongs). No 2026 data.
Usage: python src/masked/run_masked_eval.py <codex_root> <out_dir>
"""
import csv, json, math, os, sys, warnings
from datetime import date
import numpy as np
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gt_refine"))
import panel as P

ROOT, OUT = sys.argv[1], sys.argv[2]
NOTRANSFER = len(sys.argv) > 3 and sys.argv[3] in ("notransfer", "nosteps")   # optional: drop dongs with a count transfer (find_transfers.py)
NOSTEPS = len(sys.argv) > 3 and sys.argv[3] == "nosteps"   # also drop dongs with a non-seasonal level step (find_steps.py)
os.makedirs(OUT, exist_ok=True)
LAG = P.LAG

# ---------- data: raw W (to 2025-12) and the four corrected input series ----------
weeks, dongs, W, _ = P.load_weekly_extended(ROOT, end=None)
dates, ddongs, Y, _ = P.load_daily(ROOT)
cols = [ddongs.index(c) for c in dongs]
dw, _ = P.weekly(dates, Y)
nd = len(dw)                                    # weeks covered by the daily files (to 2025-08-25)
win1 = np.array([P.DAY_ANOMALIES[0][0] <= d <= P.DAY_ANOMALIES[0][1] for d in dates])
Ymid = Y.copy(); Ymid[win1] /= 1.52
daily = {"none": Y, "midterm /1.52": Ymid, "per-dong": P.correct_s4_daily(dates, Y, pull=0.0), "S4": P.correct_s4_daily(dates, Y)}
CORR = {}
for k, Yc in daily.items():
    _, Wc = P.weekly(dates, Yc)
    CORR[k] = np.vstack([Wc[:, cols], W[nd:]])
n, N = W.shape
keep = P.size_floor(weeks, W)
KDONGS = np.array(dongs)[keep]
TRANSFERS = P.load_transfers()
if NOSTEPS:
    with open(os.path.join(P.HEAT, "data", "processed", "steps", "steps.csv"), encoding="utf-8") as f:
        TRANSFERS += [(date.fromisoformat(r["week"]), r["dong"], r["dong"]) for r in csv.DictReader(f) if r["kind"] != "seasonal"]
mask = P.anomaly_mask(weeks)
ok = np.array([not mask[t] and (t < LAG or not mask[t - LAG]) for t in range(n)])
widx = {str(w): i for i, w in enumerate(weeks)}
I_END = widx[str(P.DATA_END)]
T0 = widx["2025-04-28"]
O_MIN = 12 + LAG


def lsh(X, rows):
    s = X[rows].sum(0)
    return np.log(s / s.sum())


def truth(o, h):
    S = [t for t in range(o + 1, o + h + 1) if ok[t]]
    if len(S) < math.ceil(h / 2):
        return None, len(S)
    return (lsh(W, S) - lsh(W, [t - LAG for t in S]))[keep], len(S)


def slope(Yv):
    t = np.arange(len(Yv)) - (len(Yv) - 1) / 2
    return (t[:, None] * (Yv - Yv.mean(0))).sum(0) / (t ** 2).sum()


def zc(X):
    return (X - X.mean(0)) / X.std(0)


def feats(C, ls, o, h):
    r = lambda a, b: list(range(a, b + 1))
    lB = lsh(C, r(o + 1 - LAG, o + h - LAG))
    yo4, ly4 = lsh(C, r(o - 3, o)) - lsh(C, r(o - 3 - LAG, o - LAG)), lsh(C, r(o - 3 - LAG, o - LAG))
    yo13, ly13 = lsh(C, r(o - 12, o)) - lsh(C, r(o - 12 - LAG, o - LAG)), lsh(C, r(o - 12 - LAG, o - LAG))
    X = np.c_[yo4, yo13, ly4 - lB, ly13 - lB, slope(ls[o - 12:o + 1]), slope(ls[o - 25:o + 1])][keep]
    return X


def evaluate(pred, g):
    tt = P.topk(g)
    return [P.spearman(pred, g), len(P.topk(pred) & tt) / len(tt), len(P.topk(pred, 0.2) & tt) / len(tt)]


METHODS = ["momentum", "change_4w", "blend", "linear", "logistic"]
A_GRID = [round(0.05 * i, 2) for i in range(11)]
rows, agrid_rows, coverage = [], [], []
for cname, C in CORR.items():
    ls = np.log(C / C.sum(1, keepdims=True))
    for h in (4, 8, 13):
        origins = list(range(O_MIN, n - h))
        G = {}
        for o in origins:
            g, m = truth(o, h)
            if cname == "S4":
                coverage.append({"h": h, "origin": str(weeks[o]), "scored_weeks": m, "scored": g is not None,
                                 "old_clean_test": o >= T0 and not mask[o + 1:o + h + 1].any() and o + h <= I_END})
            if g is not None:
                G[o] = g
        FX = {o: feats(C, ls, o, h) for o in G}
        if NOTRANSFER:          # drop dongs with a count transfer in the weeks this origin reads (truth top 10% among the rest)
            for o in G:
                m = ~np.isin(KDONGS, list(P.transfer_affected(weeks, o, h, TRANSFERS)))
                G[o], FX[o] = G[o][m], FX[o][m]
        for o in G:
            X = FX[o]
            grp = "to_2025_08" if o + h <= I_END else "touches_2025_09"
            pr = {"momentum": X[:, 1], "change_4w": X[:, 0], "blend": X[:, 0] + 0.25 * X[:, 2]}
            tr = [p for p in G if p + h <= o]
            fitted = len(tr) >= 10
            if fitted:
                Xtr = np.vstack([zc(FX[p]) for p in tr])
                ytr = np.concatenate([zc(G[p][:, None])[:, 0] for p in tr])
                ctr = np.concatenate([np.isin(np.arange(len(G[p])), list(P.topk(G[p]))) for p in tr]).astype(int)
                pr["linear"] = zc(X) @ np.linalg.lstsq(Xtr, ytr, rcond=None)[0]
                pr["logistic"] = LogisticRegression(C=1.0, max_iter=2000).fit(Xtr, ctr).predict_proba(zc(X))[:, 1]
            old = o >= T0 and not mask[o + 1:o + h + 1].any() and o + h <= I_END
            for m, p in pr.items():
                s = evaluate(p, G[o])
                rows.append({"correction": cname, "h": h, "group": grp, "origin": str(weeks[o]), "fitted_available": fitted,
                             "old_clean_test": old, "method": m, "spearman": s[0], "emerging_P@10": s[1], "top10_in_top20": s[2]})
            if cname == "S4" and grp == "to_2025_08":
                for a in A_GRID:
                    s = evaluate(X[:, 0] + a * X[:, 2], G[o])
                    agrid_rows.append({"h": h, "origin": str(weeks[o]), "a": a, "spearman": s[0], "emerging_P@10": s[1]})


def summarise(sel):
    out = {}
    for m in METHODS:
        rs = [r for r in sel if r["method"] == m]
        if rs:
            out[m] = {k: round(float(np.mean([r[k] for r in rs])), 3) for k in ("emerging_P@10", "top10_in_top20", "spearman")}
    return out


summary = {"ok_weeks_note": "a week is scored if it and the week a year earlier are outside panel.ANOMALIES", "results": {}}
for cname in CORR:
    for h in (4, 8, 13):
        R = [r for r in rows if r["correction"] == cname and r["h"] == h]
        d = {}
        for grp in ("to_2025_08", "touches_2025_09"):
            Rg = [r for r in R if r["group"] == grp]
            Rf = [r for r in Rg if r["fitted_available"]]
            d[grp] = {"origins_all": len({r["origin"] for r in Rg}), "rules_all_origins": summarise([r for r in Rg if r["method"] in ("momentum", "change_4w", "blend")]),
                      "origins_fitted": len({r["origin"] for r in Rf}), "all_methods_fitted_origins": summarise(Rf)}
            base = {r["origin"]: r["emerging_P@10"] for r in Rf if r["method"] == "blend"}
            d[grp]["P@10_vs_blend_better_equal_worse"] = {
                m: [sum(r["emerging_P@10"] > base[r["origin"]] + 1e-9 for r in Rf if r["method"] == m),
                    sum(abs(r["emerging_P@10"] - base[r["origin"]]) <= 1e-9 for r in Rf if r["method"] == m),
                    sum(r["emerging_P@10"] < base[r["origin"]] - 1e-9 for r in Rf if r["method"] == m)] for m in METHODS if m != "blend"}
        Ro = [r for r in R if r["old_clean_test"]]
        d["old_clean_test"] = {"origins": len({r["origin"] for r in Ro}), "methods": summarise(Ro)}
        summary["results"].setdefault(cname, {})[h] = d
summary["a_grid_S4_to_2025_08"] = {h: {a: round(float(np.mean([r["spearman"] for r in agrid_rows if r["h"] == h and r["a"] == a])), 4) for a in A_GRID} for h in (4, 8, 13)}
summary["a_grid_S4_to_2025_08_P@10"] = {h: {a: round(float(np.mean([r["emerging_P@10"] for r in agrid_rows if r["h"] == h and r["a"] == a])), 4) for a in A_GRID} for h in (4, 8, 13)}
cov = [c for c in coverage]
summary["coverage_S4"] = {h: {"origins": sum(c["h"] == h for c in cov), "scored": sum(c["h"] == h and c["scored"] for c in cov),
                              "scored_to_2025_08": sum(c["h"] == h and c["scored"] and date.fromisoformat(c["origin"]) <= weeks[I_END - h] for c in cov),
                              "old_clean_test": sum(c["h"] == h and c["old_clean_test"] for c in cov),
                              "mean_scored_weeks": round(float(np.mean([c["scored_weeks"] for c in cov if c["h"] == h and c["scored"]])), 2)} for h in (4, 8, 13)}
json.dump(summary, open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for name, rs in (("scores_by_origin.csv", rows), ("a_grid_by_origin.csv", agrid_rows), ("coverage.csv", coverage)):
    with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rs[0])); w.writeheader()
        for r in rs:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
print(json.dumps(summary["coverage_S4"], indent=1))
for cname in CORR:
    for h in (4, 8, 13):
        d = summary["results"][cname][h]
        print(cname, h, "main", d["to_2025_08"]["origins_all"], d["to_2025_08"]["rules_all_origins"])
        print("   fitted", d["to_2025_08"]["origins_fitted"], d["to_2025_08"]["all_methods_fitted_origins"], d["to_2025_08"]["P@10_vs_blend_better_equal_worse"])
        print("   ext", d["touches_2025_09"]["origins_all"], d["touches_2025_09"]["rules_all_origins"])
        print("   old", d["old_clean_test"])
print(json.dumps(summary["a_grid_S4_to_2025_08"], indent=0))
