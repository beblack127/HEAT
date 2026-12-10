"""Score TFT / TimeXer forecasts (src/attn/run_attn.py) with the team rules (config/jaemin_plan.yaml).

Emerging: 13 weeks, masked origins with target end <= DATA_END, size floor minus count-transfer dongs; the candidate is
the mean of the seeds' medians. Compared per origin with 준혁 ridge v2_final and blend from
reports/ridge_check/ridge_rescored_by_origin.csv (same truth). Rule: mean P@10, moving block bootstrap (L=13, 10000,
seed 0) share above 0, 13-week blocks, spearman within 0.01; also the 11 origins not used to choose ridge v2_final.
Level: WAPE on masked weeks over the 40 level origins vs baseline_v2 (as src/audience/run_audience_metrics.py), and
coverage of the q10-q90 range.
Usage: python src/attn/score_attn.py <codex_root> <pred_dir> <out_dir> [model ...]
"""
import glob, json, math, os, sys
from datetime import date, timedelta
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gt_refine"))
import panel as P

ROOT, PRED, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
MODELS = sys.argv[4:] or ["tft", "timexer"]
HEAT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.makedirs(OUT, exist_ok=True)
H, LAG, LAM = 13, P.LAG, 4
weeks, dongs, W, C = P.load_weekly_extended(ROOT)
n = len(weeks); widx = {w: i for i, w in enumerate(weeks)}
keep = P.size_floor(weeks, W); KD = np.array(dongs)[keep]
mask = P.anomaly_mask(weeks)
ok = np.array([not mask[t] and (t < LAG or not mask[t - LAG]) for t in range(n)])
TR = P.load_transfers()
lsh = lambda X, rows: np.log(X[rows].sum(0) / X[rows].sum())
rid = pd.read_csv(os.path.join(HEAT, "reports", "ridge_check", "ridge_rescored_by_origin.csv"))
rid = rid[rid.transfer == "notransfer"].set_index("origin")


def load(model):
    fs = sorted(glob.glob(os.path.join(PRED, f"{model}_seed*.csv")))
    if not fs:
        return None, 0
    d = pd.concat([pd.read_csv(f, dtype={"unique_id": str}) for f in fs])
    g = d.groupby(["origin", "unique_id", "ds"])[["q10", "q50", "q90"]].mean().reset_index()
    return g, len(fs)


def mat(g, o, col):
    s = g[g.origin == str(weeks[o])]
    if s.empty:
        return None
    return s.pivot(index="ds", columns="unique_id", values=col).reindex(index=[str(weeks[t]) for t in range(o + 1, o + H + 1)], columns=dongs).to_numpy(float)


def mbb(d, L=13, B=10000):
    rng = np.random.default_rng(0); n_ = len(d); k = int(np.ceil(n_ / L))
    idx = (rng.integers(0, n_, size=(B, k))[:, :, None] + np.arange(L)) % n_
    m = d[idx.reshape(B, -1)[:, :n_]].mean(1)
    return float((m > 0).mean())


def blocks(origins, d):
    d0 = date.fromisoformat(origins[0]); blk = np.array([(date.fromisoformat(o) - d0).days // 7 // H for o in origins])
    bm = np.array([d[blk == b].mean() for b in sorted(set(blk))])
    return [int((bm > 1e-9).sum()), int((abs(bm) <= 1e-9).sum()), int((bm < -1e-9).sum())]


# baseline_v2 level forecasts (40 origins)
REF = lambda t: widx[P.holiday_ref_week(weeks[t])]
m23 = W[[i for i, w in enumerate(weeks) if w.year == 2023]].mean(0)
Lv = {}
for o in range(LAG + 12, n - H):
    T = [t for t in range(o + 1, o + H + 1) if not mask[t]]
    if T:
        Lv[o] = (C[o - 12:o + 1].mean(0), C[[REF(t) for t in T]], W[T], T)
ev = [o for o in Lv if sum(p + H <= o for p in Lv) >= 10]
BV2 = {}
for o in ev:
    tr = [p for p in Lv if p + H <= o]
    D = np.vstack([(Lv[p][1] - Lv[p][0]) / m23 for p in tr]); E = np.vstack([(Lv[p][2] - Lv[p][0]) / m23 for p in tr])
    num, S = (D * E).sum(0), (D ** 2).sum(0); cg = num.sum() / S.sum()
    w = cg + S / (S + LAM * np.median(S)) * (num / S - cg)
    BV2[o] = Lv[o][0] + w * (Lv[o][1] - Lv[o][0])

summary = {}
for model in MODELS:
    g, ns = load(model)
    if g is None:
        continue
    rows, lrows = [], []
    for o in range(12 + LAG, n - H):
        S = [t for t in range(o + 1, o + H + 1) if ok[t]]
        q50 = mat(g, o, "q50")
        if q50 is None:
            continue
        if len(S) >= math.ceil(H / 2) and str(weeks[o]) in rid.index:
            km = ~np.isin(KD, list(P.transfer_affected(weeks, o, H, TR)))
            gt = (lsh(W, S) - lsh(W, [t - LAG for t in S]))[keep][km]
            s = q50[[t - o - 1 for t in S]].sum(0)
            p = (np.log(s / s.sum()) - lsh(W, [t - LAG for t in S]))[keep][km]
            tt = P.topk(gt); r = rid.loc[str(weeks[o])]
            rows.append({"origin": str(weeks[o]), "P@10": round(len(P.topk(p) & tt) / len(tt), 4), "spearman": P.spearman(p, gt),
                         "ridge_P@10": r["ridge_P@10"], "ridge_spearman": r["ridge_spearman"], "blend_P@10": r["blend_P@10"],
                         "seen_in_v2_final_choice": bool(r["seen_in_v2_final_choice"])})
        if o in BV2:
            T = Lv[o][3]; Y = Lv[o][2]; rows_ = [t - o - 1 for t in T]
            F = q50[rows_]; lo_, hi_ = mat(g, o, "q10")[rows_], mat(g, o, "q90")[rows_]
            lrows.append({"origin": str(weeks[o]), "wape": float(np.abs(Y - F).sum() / Y.sum()), "wape_v2": float(np.abs(Y - BV2[o]).sum() / Y.sum()),
                          "coverage80": float(((Y >= lo_) & (Y <= hi_)).mean())})
    em, lv = pd.DataFrame(rows), pd.DataFrame(lrows)
    em.to_csv(os.path.join(OUT, f"{model}_emerging_by_origin.csv"), index=False, float_format="%.4f")
    lv.to_csv(os.path.join(OUT, f"{model}_level_by_origin.csv"), index=False, float_format="%.4f")
    res = {"seeds": ns}
    if len(em):
        d = (em["P@10"] - em["ridge_P@10"]).to_numpy()
        res["emerging"] = {"origins": len(em), "P@10": round(em["P@10"].mean(), 4), "ridge_P@10": round(em["ridge_P@10"].mean(), 4),
                           "blend_P@10": round(em["blend_P@10"].mean(), 4), "spearman": round(em.spearman.mean(), 4),
                           "ridge_spearman": round(em.ridge_spearman.mean(), 4),
                           "origin_better_equal_worse": [int((d > 1e-9).sum()), int((abs(d) <= 1e-9).sum()), int((d < -1e-9).sum())],
                           "bootstrap_share_above_0": round(mbb(d), 3) if len(d) >= 13 else None,
                           "blocks_13w": blocks(list(em.origin), d)}
        u = em[~em.seen_in_v2_final_choice]
        if len(u):
            res["emerging"]["not_seen_in_choice"] = {"origins": len(u), "P@10": round(u["P@10"].mean(), 4), "ridge_P@10": round(u["ridge_P@10"].mean(), 4)}
        r = res["emerging"]
        r["rule_S4_conditions_1_to_4"] = {"1_mean_higher": r["P@10"] > r["ridge_P@10"], "2_bootstrap_ge_0.90": (r["bootstrap_share_above_0"] or 0) >= 0.9,
                                          "3_blocks_won_ge_lost": r["blocks_13w"][0] >= r["blocks_13w"][2],
                                          "4_spearman_within_0.01": r["spearman"] >= r["ridge_spearman"] - 0.01}
    if len(lv):
        dl = (lv.wape_v2 - lv.wape).to_numpy()
        res["level"] = {"origins": len(lv), "wape": round(lv.wape.mean(), 4), "wape_baseline_v2": round(lv.wape_v2.mean(), 4),
                        "bootstrap_share_better": round(mbb(dl), 3) if len(dl) >= 13 else None, "coverage80": round(lv.coverage80.mean(), 3)}
    summary[model] = res
json.dump(summary, open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))
print(json.dumps(summary, ensure_ascii=False, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)))
