"""Per-dong coefficients pulled toward a shared value (partial pooling), for the emerging score and the level forecast.

Each rule keeps one coefficient. Per dong j it is estimated by least squares on earlier origins, then pulled
toward the pooled value:  c_j = c_g + k_j (c_hat_j - c_g),  k_j = S_j / (S_j + lam * median_j S_j),
S_j = the dong's sum of squared regressor. lam = 0: own estimate; lam = inf: the pooled value.
Every fit is walk-forward: origin o uses earlier origins whose (masked) target has ended (p + h <= o), at least 10.

Emerging (318 dongs, size floor): pred = change_4w + a_j * base_step (reports/boost). Regression of
(g - change_4w) on base_step, both demeaned across dongs per origin. Truth = masked raw g (reports/masked).
Level (all dongs): weekly forecast for weeks o+1..o+13, y_hat = M + w_j (LY - M), M = mean of the last 13 weeks,
LY = same week a year earlier (S4-corrected input). w = 0.5 is the midterm 1:1 baseline. Regression of (y - M)
on (LY - M), scaled by the dong's 2023 mean. Target weeks inside panel.ANOMALIES are not scored. WAPE.
lam is chosen on the first half of the evaluation origins (by date) and reported on the second half; the curve
over all origins is shown too.
Data: 20-39, purposes 4+5+7, day-level S4 inputs, raw truth, data to 2025-08-31. No 2026 data.
Usage: python src/partial_pool/run_partial_pool.py <codex_root> <out_dir>
"""
import csv, json, math, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gt_refine"))
import panel as P

ROOT, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
LAG = P.LAG
weeks, dongs, W, C = P.load_weekly_extended(ROOT)
n, N = W.shape
keep = P.size_floor(weeks, W)
mask = P.anomaly_mask(weeks)
ok = np.array([not mask[t] and (t < LAG or not mask[t - LAG]) for t in range(n)])
LAMS = [0, 0.25, 1, 4, 16, math.inf]
m23 = W[[i for i, w in enumerate(weeks) if w.year == 2023]].mean(0)


def lsh(X, rows):
    s = X[rows].sum(0)
    return np.log(s / s.sum())


def pool(num, S, lam):
    """num, S: per-dong sums. Returns per-dong coefficients pulled toward the pooled value."""
    cg = num.sum() / S.sum()
    if lam == math.inf:
        return np.full(len(S), cg)
    k = S / (S + lam * np.median(S))
    return cg + k * (num / S - cg)


def lam_name(l):
    return "pooled (lam=inf)" if l == math.inf else f"lam={l}"


out, rows = {}, []
# ---------------- emerging ----------------
O_MIN = 12 + LAG
out["emerging"] = {}
for h in (4, 8, 13):
    E = {}
    for o in range(O_MIN, n - h):
        S = [t for t in range(o + 1, o + h + 1) if ok[t]]
        if len(S) < math.ceil(h / 2):
            continue
        g = (lsh(W, S) - lsh(W, [t - LAG for t in S]))[keep]
        r = lambda a, b: list(range(a, b + 1))
        yo4 = (lsh(C, r(o - 3, o)) - lsh(C, r(o - 3 - LAG, o - LAG)))[keep]
        bs = (lsh(C, r(o - 3 - LAG, o - LAG)) - lsh(C, r(o + 1 - LAG, o + h - LAG)))[keep]
        E[o] = (yo4, bs, g)
    ev = [o for o in E if sum(p + h <= o for p in E) >= 10]
    res = {}
    for o in ev:
        tr = [p for p in E if p + h <= o]
        R = np.vstack([(E[p][2] - E[p][0]) - (E[p][2] - E[p][0]).mean() for p in tr])
        B = np.vstack([E[p][1] - E[p][1].mean() for p in tr])
        num, S = (B * R).sum(0), (B ** 2).sum(0)
        yo4, bs, g = E[o]
        preds = {"change_4w": yo4, "blend a=0.25 (fixed)": yo4 + 0.25 * bs}
        for l in LAMS:
            preds["per-dong a, " + lam_name(l)] = yo4 + pool(num, S, l) * bs
        tt = P.topk(g)
        for m, p in preds.items():
            rows.append({"part": "emerging", "h": h, "origin": str(weeks[o]), "method": m,
                         "spearman": P.spearman(p, g), "P@10": len(P.topk(p) & tt) / len(tt)})
        res.setdefault("a_pooled", []).append(float(num.sum() / S.sum()))
        res.setdefault("a_own_iqr", []).append([float(np.percentile(num / S, 25)), float(np.percentile(num / S, 75))])
    out["emerging"][h] = {"origins": len(ev), "range": [str(weeks[ev[0]]), str(weeks[ev[-1]])],
                          "a_pooled_first_last": [round(res["a_pooled"][0], 3), round(res["a_pooled"][-1], 3)],
                          "a_own_iqr_last": [round(x, 2) for x in res["a_own_iqr"][-1]]}

# ---------------- level ----------------
H = 13
L = {}
for o in range(LAG + 12, n - H):
    T = [t for t in range(o + 1, o + H + 1) if not mask[t]]
    if not T:
        continue
    M = C[o - 12:o + 1].mean(0)
    LY = C[[t - LAG for t in T]]
    L[o] = (M, LY, W[T])
ev = [o for o in L if sum(p + H <= o for p in L) >= 10]
for o in ev:
    tr = [p for p in L if p + H <= o]
    D = np.vstack([(L[p][1] - L[p][0]) / m23 for p in tr])
    Ee = np.vstack([(L[p][2] - L[p][0]) / m23 for p in tr])
    num, S = (D * Ee).sum(0), (D ** 2).sum(0)
    M, LY, Yt = L[o]
    ws = {"1:1 (w=0.5, midterm baseline)": np.full(N, 0.5), "recent 13-week mean (w=0)": np.zeros(N), "last year same week (w=1)": np.ones(N)}
    for l in LAMS:
        ws["per-dong w, " + lam_name(l)] = pool(num, S, l)
    for m, w in ws.items():
        F = M + w * (LY - M)
        ae = np.abs(Yt - F).sum(0)
        rows.append({"part": "level", "h": H, "origin": str(weeks[o]), "method": m, "abs_err": float(ae.sum()), "actual": float(Yt.sum()),
                     "dong_abs_err": ae, "dong_actual": Yt.sum(0)})
out["level"] = {"origins": len(ev), "range": [str(weeks[ev[0]]), str(weeks[ev[-1]])], "dongs": N}


def summ(part, h, sel_origins):
    R = [r for r in rows if r["part"] == part and r["h"] == h and r["origin"] in sel_origins]
    ms = list(dict.fromkeys(r["method"] for r in R))
    if part == "emerging":
        return {m: {k: round(float(np.mean([r[k] for r in R if r["method"] == m])), 4) for k in ("P@10", "spearman")} for m in ms}
    return {m: round(sum(r["abs_err"] for r in R if r["method"] == m) / sum(r["actual"] for r in R if r["method"] == m), 4) for m in ms}


for part, hs in (("emerging", (4, 8, 13)), ("level", (13,))):
    for h in hs:
        ors = sorted({r["origin"] for r in rows if r["part"] == part and r["h"] == h})
        first, second = ors[:len(ors) // 2], ors[len(ors) // 2:]
        allr, f, s = summ(part, h, ors), summ(part, h, first), summ(part, h, second)
        key = (lambda v: v["spearman"]) if part == "emerging" else (lambda v: -v)
        cand = [m for m in f if m.startswith("per-dong")]
        pick = max(cand, key=lambda m: key(f[m]))
        d = out[part][h] if part == "emerging" else out[part]
        d.update({"all_origins": allr, "first_half": {"origins": [first[0], first[-1], len(first)], **f},
                  "second_half": {"origins": [second[0], second[-1], len(second)], **s},
                  "lam_picked_on_first_half": pick, "second_half_picked": s[pick]})
        if part == "emerging":
            R = [r for r in rows if r["part"] == part and r["h"] == h]
            base = {r["origin"]: r for r in R if r["method"] == "blend a=0.25 (fixed)"}
            d["vs_fixed_blend_spearman_better_of"] = {m: [sum(r["spearman"] > base[r["origin"]]["spearman"] for r in R if r["method"] == m), len(base)]
                                                     for m in allr if m.startswith("per-dong")}
        else:
            R = [r for r in rows if r["part"] == "level"]
            def dong_wape(m):
                ae = sum(r["dong_abs_err"] for r in R if r["method"] == m); ac = sum(r["dong_actual"] for r in R if r["method"] == m)
                return ae / ac
            b = dong_wape("1:1 (w=0.5, midterm baseline)")
            d["dongs_better_than_1to1"] = {m: [int((dong_wape(m) < b - 1e-12).sum()), N] for m in allr if m != "1:1 (w=0.5, midterm baseline)"}
            d["dong_wape_median"] = {m: round(float(np.median(dong_wape(m))), 4) for m in allr}
            terc = np.digitize(m23, np.quantile(m23, [1 / 3, 2 / 3]))           # 0 small, 1 middle, 2 large (2023 mean)
            def tw(m, k):
                ae = sum(r["dong_abs_err"] for r in R if r["method"] == m); ac = sum(r["dong_actual"] for r in R if r["method"] == m)
                return round(float(ae[terc == k].sum() / ac[terc == k].sum()), 4)
            d["wape_by_size_tercile_small_mid_large"] = {m: [tw(m, k) for k in range(3)] for m in allr}
            d["dongs_better_by_size_tercile"] = {m: [int(((dong_wape(m) < b - 1e-12) & (terc == k)).sum()) for k in range(3)] for m in allr if m.startswith("per-dong")}
            base = {r["origin"]: r["abs_err"] / r["actual"] for r in R if r["method"] == "1:1 (w=0.5, midterm baseline)"}
            d["vs_1to1_origins_better_of"] = {m: [sum(r["abs_err"] / r["actual"] < base[r["origin"]] for r in R if r["method"] == m), len(base)] for m in allr}
            # spread of the per-dong weights at the last origin
            tr = [p for p in L if p + H <= ev[-1]]
            D = np.vstack([(L[p][1] - L[p][0]) / m23 for p in tr]); Ee = np.vstack([(L[p][2] - L[p][0]) / m23 for p in tr])
            num, S = (D * Ee).sum(0), (D ** 2).sum(0)
            d["w_last_origin"] = {"pooled": round(float(num.sum() / S.sum()), 3), **{lam_name(l): [round(float(np.percentile(pool(num, S, l), q)), 3) for q in (10, 50, 90)] for l in (0, 1, 4)}}

json.dump(out, open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
with open(os.path.join(OUT, "scores_by_origin.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["part", "h", "origin", "method", "spearman", "P@10", "WAPE"])
    for r in rows:
        w.writerow([r["part"], r["h"], r["origin"], r["method"], f"{r.get('spearman', float('nan')):.4f}", f"{r.get('P@10', float('nan')):.4f}",
                    f"{r['abs_err'] / r['actual']:.4f}" if "abs_err" in r else ""])
print(json.dumps(out, ensure_ascii=False, indent=1))
