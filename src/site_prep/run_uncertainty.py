"""Three numbers for the final dong page, checked on the masked walk-forward backtest:

1. Level forecast range (80%): forecast = per-dong w, lam=4 (reports/partial_pool). Log errors log(y / y_hat) from
   earlier origins whose 13 weeks have ended (at least 10) give the 10% and 90% quantiles. Variants:
     A  pooled quantiles per horizon step (1..13)
     B  per horizon step and dong size tercile (2023 mean)
     C  per horizon step, errors divided by a per-dong scale pulled toward the pooled scale
        (s_j^2 = (n_j v_j + K v_pool) / (n_j + K), K = 52 errors), range = y_hat * exp(s_j * q)
   Checked by coverage (share of actual weeks inside the range; target 0.80) overall, by size, by dong.
2. Emerging probability: the chance that a dong is in the true top 10% given its rank under the blend
   (reports/boost). Rank groups 1-10, 11-20, 21-32, 33-48, 49-80, 81+ (318 dongs, top 10% = 32). The rate of
   each group is counted on earlier origins (p + h <= o, at least 10) and checked against what happened
   (reliability, Brier score vs a flat 0.10).
3. Dong reliability label: past level WAPE per dong. Labels (low / middle / high error, terciles) from the first
   half of the origins are checked against the second half (rank correlation across dongs).
Truth is raw data with anomalous weeks dropped (reports/masked); inputs are S4-corrected; data to 2025-08-31.
Usage: python src/site_prep/run_uncertainty.py <codex_root> <out_dir>
"""
import csv, json, math, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gt_refine"))
import panel as P

ROOT, OUT = sys.argv[1], sys.argv[2]
ALIGNED = len(sys.argv) > 3 and sys.argv[3] == "aligned"   # baseline_v2: 'same week last year' aligned to 설·추석
os.makedirs(OUT, exist_ok=True)
LAG, H, LAM, K = P.LAG, 13, 4, 52
_widx = None
def REF(t):
    global _widx
    if not ALIGNED:
        return t - LAG
    if _widx is None:
        _widx = {w: i for i, w in enumerate(weeks)}
    return _widx[P.holiday_ref_week(weeks[t])]
weeks, dongs, W, C = P.load_weekly_extended(ROOT)
n, N = W.shape
keep = P.size_floor(weeks, W)
mask = P.anomaly_mask(weeks)
ok = np.array([not mask[t] and (t < LAG or not mask[t - LAG]) for t in range(n)])
m23 = W[[i for i, w in enumerate(weeks) if w.year == 2023]].mean(0)
terc = np.digitize(m23, np.quantile(m23, [1 / 3, 2 / 3]))
out = {}


def pool(num, S, lam):
    cg = num.sum() / S.sum()
    k = S / (S + lam * np.median(S))
    return cg + k * (num / S - cg)


# ---------------- 1. level forecasts and ranges ----------------
L = {}
for o in range(LAG + 12, n - H):
    T = [t for t in range(o + 1, o + H + 1) if not mask[t]]
    if T:
        L[o] = (C[o - 12:o + 1].mean(0), C[[REF(t) for t in T]], W[T], np.array([t - o for t in T]))
ev = [o for o in L if sum(p + H <= o for p in L) >= 10]
F = {}
for o in ev:
    tr = [p for p in L if p + H <= o]
    D = np.vstack([(L[p][1] - L[p][0]) / m23 for p in tr]); E = np.vstack([(L[p][2] - L[p][0]) / m23 for p in tr])
    w = pool((D * E).sum(0), (D ** 2).sum(0), LAM)
    M, LY, Y, st = L[o]
    F[o] = np.maximum(M + w * (LY - M), 1e-6)
R = {o: np.log(np.maximum(L[o][2], 1e-6) / F[o]) for o in ev}       # log errors, steps x dongs
iv_or = [o for o in ev if sum(p + H <= o for p in ev) >= 10]
cover = {m: [] for m in "ABC"}           # per origin: (inside matrix, width matrix)
for o in iv_or:
    pr = [p for p in ev if p + H <= o]
    st = L[o][3]
    qa, qb, qc = {}, {}, {}
    allr = {s: np.concatenate([R[p][L[p][3] == s].ravel() for p in pr]) for s in range(1, H + 1)}
    v_pool = np.mean(np.concatenate([R[p].ravel() for p in pr]) ** 2)
    nj = sum(R[p].shape[0] for p in pr)                                # errors per dong (same for all dongs)
    vj = sum((R[p] ** 2).sum(0) for p in pr) / nj
    sj = np.sqrt((nj * vj + K * v_pool) / (nj + K))
    for s in range(1, H + 1):
        qa[s] = np.quantile(allr[s], [0.1, 0.9])
        Rs = [(R[p][L[p][3] == s]) for p in pr]
        qb[s] = [np.quantile(np.concatenate([x[:, terc == k].ravel() for x in Rs]), [0.1, 0.9]) for k in range(3)]
        qc[s] = np.quantile(np.concatenate([(x / sj).ravel() for x in Rs]), [0.1, 0.9])
    y, f = L[o][2], F[o]
    lo = {m: np.zeros_like(f) for m in "ABC"}; hi = {m: np.zeros_like(f) for m in "ABC"}
    for i, s in enumerate(st):
        lo["A"][i], hi["A"][i] = f[i] * np.exp(qa[s][0]), f[i] * np.exp(qa[s][1])
        for k in range(3):
            lo["B"][i, terc == k], hi["B"][i, terc == k] = f[i, terc == k] * np.exp(qb[s][k][0]), f[i, terc == k] * np.exp(qb[s][k][1])
        lo["C"][i], hi["C"][i] = f[i] * np.exp(sj * qc[s][0]), f[i] * np.exp(sj * qc[s][1])
    for m in "ABC":
        cover[m].append(((y >= lo[m]) & (y <= hi[m]), (hi[m] - lo[m]) / f, st))
lv = {"origins_forecast": len(ev), "origins_range_checked": len(iv_or), "range": [str(weeks[iv_or[0]]), str(weeks[iv_or[-1]])], "dongs": N, "methods": {}}
for m in "ABC":
    ins = np.vstack([c[0] for c in cover[m]]); wid = np.vstack([c[1] for c in cover[m]]); st = np.concatenate([c[2] for c in cover[m]])
    dong_cov = ins.mean(0)
    lv["methods"][m] = {"coverage": round(float(ins.mean()), 3),
                        "coverage_by_size_small_mid_large": [round(float(ins[:, terc == k].mean()), 3) for k in range(3)],
                        "coverage_by_step_1_4_8_13": [round(float(ins[st == s].mean()), 3) for s in (1, 4, 8, 13)],
                        "dongs_with_coverage_0.70_0.90": int(((dong_cov >= 0.7) & (dong_cov <= 0.9)).sum()),
                        "dongs_below_0.60": int((dong_cov < 0.6).sum()),
                        "median_relative_width": round(float(np.median(wid)), 3),
                        "median_relative_width_by_size": [round(float(np.median(wid[:, terc == k])), 3) for k in range(3)]}
out["level_range"] = lv

# ---------------- 3. dong reliability (level WAPE) ----------------
half = len(ev) // 2
def dong_wape(ors):
    ae = sum(np.abs(L[o][2] - F[o]).sum(0) for o in ors); ac = sum(L[o][2].sum(0) for o in ors)
    return ae / ac
w1, w2, wall = dong_wape(ev[:half]), dong_wape(ev[half:]), dong_wape(ev)
lab1 = np.digitize(w1, np.quantile(w1, [1 / 3, 2 / 3]))
out["reliability"] = {"rank_corr_first_vs_second_half": round(P.spearman(w1, w2), 3),
                      "second_half_wape_by_first_half_label_low_mid_high": [round(float(np.median(w2[lab1 == k])), 4) for k in range(3)],
                      "same_label_share": round(float((lab1 == np.digitize(w2, np.quantile(w2, [1 / 3, 2 / 3]))).mean()), 3),
                      "wape_all_quantiles_10_50_90": [round(float(x), 4) for x in np.quantile(wall, [0.1, 0.5, 0.9])],
                      "label_cut_points": [round(float(x), 4) for x in np.quantile(wall, [1 / 3, 2 / 3])]}
labs = np.digitize(wall, np.quantile(wall, [1 / 3, 2 / 3]))
cov_c = np.vstack([c[0] for c in cover["C"]]).mean(0)
nm = P.names()
with open(os.path.join(OUT, "dong_reliability.csv"), "w", newline="", encoding="utf-8") as f:
    wr = csv.writer(f); wr.writerow(["dong_code8", "name", "mean_2023", "past_level_wape", "label", "range80_coverage_C", "in_emerging_set"])
    for j, c in enumerate(dongs):
        wr.writerow([c, nm.get(c, ""), f"{m23[j]:.1f}", f"{wall[j]:.4f}", ["오차 작음", "보통", "오차 큼"][labs[j]], f"{cov_c[j]:.3f}", int(keep[j])])

# ---------------- 2. emerging probability by rank group ----------------
EDGES = [10, 20, 32, 48, 80, 10 ** 6]
GROUPS = ["1-10", "11-20", "21-32", "33-48", "49-80", "81+"]
def lsh(X, rows):
    s = X[rows].sum(0); return np.log(s / s.sum())
out["emerging_probability"] = {}
for h in (4, 8, 13):
    E = {}
    for o in range(12 + LAG, n - h):
        S = [t for t in range(o + 1, o + h + 1) if ok[t]]
        if len(S) < math.ceil(h / 2):
            continue
        g = (lsh(W, S) - lsh(W, [t - LAG for t in S]))[keep]
        r = lambda a, b: list(range(a, b + 1))
        pred = (lsh(C, r(o - 3, o)) - lsh(C, r(o - 3 - LAG, o - LAG)) + 0.25 * (lsh(C, r(o - 3 - LAG, o - LAG)) - lsh(C, r(o + 1 - LAG, o + h - LAG))))[keep]
        rk = np.empty(len(pred), int); rk[np.argsort(-pred)] = np.arange(1, len(pred) + 1)
        grp = np.searchsorted(EDGES, rk)            # 0..5
        hit = np.isin(np.arange(len(g)), list(P.topk(g)))
        E[o] = (grp, hit)
    ors = sorted(E)
    full = {GROUPS[k]: round(float(np.mean(np.concatenate([E[o][1][E[o][0] == k] for o in ors]))), 3) for k in range(6)}
    chk = [o for o in ors if sum(p + h <= o for p in ors) >= 10]
    pred_p, act = [], []
    for o in chk:
        pr = [p for p in ors if p + h <= o]
        rate = np.array([(np.concatenate([E[p][1][E[p][0] == k] for p in pr]).sum() + 0.1) / (np.concatenate([E[p][1][E[p][0] == k] for p in pr]).size + 1) for k in range(6)])
        pred_p.append(rate[E[o][0]]); act.append(E[o][1].astype(float))
    pp, aa = np.concatenate(pred_p), np.concatenate(act)
    grp_all = np.concatenate([E[o][0] for o in chk])
    out["emerging_probability"][h] = {
        "origins_all": len(ors), "origins_checked": len(chk),
        "hit_rate_by_rank_group_all_origins": full,
        "walk_forward_check_by_group": {GROUPS[k]: {"predicted": round(float(pp[grp_all == k].mean()), 3), "actual": round(float(aa[grp_all == k].mean()), 3)} for k in range(6)},
        "brier": round(float(np.mean((pp - aa) ** 2)), 4), "brier_flat_0.10": round(float(np.mean((0.1 - aa) ** 2)), 4)}

json.dump(out, open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
