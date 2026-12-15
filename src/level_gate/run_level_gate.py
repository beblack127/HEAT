"""Level-shift gate experiment (config/level_gate_plan.yaml). baseline_v2 vs gate (shape-only forecast for dongs whose level
moved), threshold chosen walk-forward, 4 input corrections x {no lag, fill_lastyear}. 40 level origins, 424 dongs, 13 weeks.
Usage: python src/level_gate/run_level_gate.py <codex_root> <ridge_runs_root> <out_dir>
"""
import calendar, json, os, sys
from datetime import date, timedelta
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gt_refine"))
import panel as P

ROOT, RID, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
LAG, H, LAM = P.LAG, 13, 4
XGRID = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, None]          # None = off (baseline_v2)
COL = "ridge|base_lag0_aligned+holiday+festival_sens+semester+semester_amp|blend_aligned_level"

weeks, dongs, W, C = P.load_weekly_extended(ROOT)
n, N = W.shape
widx = {w: i for i, w in enumerate(weeks)}
mask = P.anomaly_mask(weeks)
REF = lambda t: widx[P.holiday_ref_week(weeks[t])]
m23 = W[[i for i, w in enumerate(weeks) if w.year == 2023]].mean(0)
dates, dd, Y, _ = P.load_daily(ROOT)
cols = [dd.index(c) for c in dongs]
win1 = np.array([P.DAY_ANOMALIES[0][0] <= x <= P.DAY_ANOMALIES[0][1] for x in dates]); Ym = Y.copy(); Ym[win1] /= 1.52
CORR = {"s4": C, "none": W, "legacy": P.weekly(dates, Ym)[1][:, cols][:n], "perdong": P.weekly(dates, P.correct_s4_daily(dates, Y, pull=0.0))[1][:, cols][:n]}


def last_known_week(p):
    """heat_ml.common.release_lag.last_known_week: last Sunday of the last month published (10th of next month) by p."""
    y, m = p.year, p.month
    if p.day < 10:
        m -= 1
    m -= 1
    while m < 1:
        y, m = y - 1, m + 12
    last = date(y, m, calendar.monthrange(y, m)[1])
    return last - timedelta(days=(last.weekday() + 1) % 7)


def known_index(o, lag):
    if not lag:
        return o
    a = last_known_week(weeks[o] + timedelta(days=6))
    return max(i for i in range(o + 1) if weeks[i] + timedelta(days=6) <= a)


def history(X, o, ka):
    """Rows o-12..o as known at origin o: rows > ka filled with fill_lastyear."""
    Hh = X[o - 12:o + 1].copy()
    if ka < o:
        rec = X[ka - 3:ka + 1].sum(0); ly4 = X[ka - 55:ka - 51].sum(0)
        for i in range(ka + 1, o + 1):
            v = X[i - 52] * rec / ly4
            Hh[i - (o - 12)] = np.where(np.isfinite(v) & (v > 0), v, rec / 4)
    return Hh


def prepare(X, lag):
    O = {}
    for o in range(LAG + 12, n - H):
        T = [t for t in range(o + 1, o + H + 1) if not mask[t]]
        if T:
            ka = known_index(o, lag)
            O[o] = dict(M=history(X, o, ka).mean(0), LY=X[[REF(t) for t in T]], LYM=X[o - 12 - 52:o + 1 - 52].mean(0), Y=W[T], T=T, ka=ka)
    return O


def fit(tr, O, key):
    D = np.vstack([(O[p]["LY"] - O[p][key]) / m23 for p in tr]); E = np.vstack([(O[p]["Y"] - O[p]["M"]) / m23 for p in tr])
    num, S = (D * E).sum(0), (D ** 2).sum(0); cg = num.sum() / S.sum()
    return cg + S / (S + LAM * np.median(S)) * (num / S - cg)


def forecasts(d, w1, w2):
    base = d["M"] + w1 * (d["LY"] - d["M"])
    shape = d["M"] * (d["LY"] / np.maximum(d["LYM"], 1)) ** np.clip(w2, 0, 1.5)
    lr = np.log(d["M"] / np.maximum(d["LYM"], 1)); g = np.abs(lr - np.median(lr))
    return base, shape, g


def run(X, lag):
    O = prepare(X, lag)
    ev = [o for o in O if sum(p + H <= o for p in O) >= 10]      # the 40 level origins (same as without lag)
    res, cells = [], {}
    for o in ev:
        tr = [p for p in O if p + H <= O[o]["ka"]]
        w1, w2 = fit(tr, O, "M"), fit(tr, O, "LYM")
        best = None
        for x in XGRID:
            a = y = 0.0
            for p in tr:
                b, s, g = forecasts(O[p], w1, w2); F = b if x is None else np.where(g > x, s, b)
                a += np.abs(O[p]["Y"] - F).sum(); y += O[p]["Y"].sum()
            if best is None or a / y < best[0] - 1e-12:
                best = (a / y, x)
        x = best[1]; d = O[o]
        b, s, g = forecasts(d, w1, w2); Fg = b if x is None else np.where(g > x, s, b)
        Yt = d["Y"]
        res.append({"origin": str(weeks[o]), "train_origins": len(tr), "x": "off" if x is None else x,
                    "switched": 0.0 if x is None else float((g > x).mean()),
                    "wape_v2": np.abs(Yt - b).sum() / Yt.sum(), "wape_gate": np.abs(Yt - Fg).sum() / Yt.sum()})
        cells[o] = (d["T"], Yt, b, Fg)
    return pd.DataFrame(res), cells


def mbb(dv, L=13, B=10000):
    rng = np.random.default_rng(0); n_ = len(dv); kk = int(np.ceil(n_ / L))
    idx = (rng.integers(0, n_, size=(B, kk))[:, :, None] + np.arange(L)) % n_
    return float((dv[idx.reshape(B, -1)[:, :n_]].mean(1) > 0).mean())


def blocks(origins, dv):
    d0 = date.fromisoformat(origins[0]); blk = np.array([(date.fromisoformat(o) - d0).days // 7 // H for o in origins])
    bm = np.array([dv[blk == b].mean() for b in sorted(set(blk))])
    return [int((bm > 1e-9).sum()), int((abs(bm) <= 1e-9).sum()), int((bm < -1e-9).sum())]


def ridge_wape(cells, folder):
    out = {}
    for o, (T, Yt, _, _) in cells.items():
        f = os.path.join(RID, folder, f"ridge_{weeks[o] + timedelta(days=6)}.csv.gz")
        if not os.path.exists(f):
            continue
        r = pd.read_csv(f, dtype={"unit": str}, usecols=["unit", "week_end", COL])
        r["ds"] = pd.to_datetime(r.week_end).dt.date - timedelta(days=6)
        R = r.pivot(index="ds", columns="unit", values=COL).reindex(index=[weeks[t] for t in T], columns=dongs).to_numpy(float)
        if np.isnan(R).any():
            continue
        out[o] = np.abs(Yt - R).sum() / Yt.sum()
    return out


st = pd.read_csv(os.path.join(P.HEAT, "data", "processed", "steps", "steps.csv"), dtype={"dong": str})
step_d = set(st.loc[st.kind != "seasonal", "dong"]); tf = P.load_transfers(); tf_d = {c for _, u, dn in tf for c in (u, dn)}
cls = np.array(["transfer" if c in tf_d else "step" if c in step_d else "other" for c in dongs])


def summarize(r, cells):
    dv = (r.wape_v2 - r.wape_gate).to_numpy()
    Yall = np.concatenate([c[1] for c in cells.values()]); Ball = np.concatenate([c[2] for c in cells.values()]); Gall = np.concatenate([c[3] for c in cells.values()])
    e13 = lambda k: np.concatenate([np.abs(c[1].mean(0) - c[k].mean(0)) / c[1].mean(0) for c in cells.values()])
    s = {"wape_mean": [round(r.wape_v2.mean() * 100, 3), round(r.wape_gate.mean() * 100, 3)],
         "wape_pooled": [round(np.abs(Yall - Ball).sum() / Yall.sum() * 100, 3), round(np.abs(Yall - Gall).sum() / Yall.sum() * 100, 3)],
         "e13_median": [round(float(np.median(e13(2))), 4), round(float(np.median(e13(3))), 4)],
         "e13_within_10pct": [round(float((e13(2) <= .1).mean()), 4), round(float((e13(3) <= .1).mean()), 4)],
         "origin_better_equal_worse": [int((dv > 1e-12).sum()), int((abs(dv) <= 1e-12).sum()), int((dv < -1e-12).sum())],
         "bootstrap_share_better": round(mbb(dv), 4), "blocks_13w": blocks(list(r.origin), dv),
         "x_chosen": r.x.astype(str).value_counts().to_dict(), "switched_mean": round(float(r.switched.mean()), 4),
         "train_origins_min": int(r.train_origins.min())}
    for k in ("step", "transfer", "other"):
        j = cls == k
        s[f"wape_pooled_{k}({int(j.sum())})"] = [round(np.abs(Yall - Ball)[:, j].sum() / Yall[:, j].sum() * 100, 2), round(np.abs(Yall - Gall)[:, j].sum() / Yall[:, j].sum() * 100, 2)]
    return s


out = {"note": "pairs are [baseline_v2, gate]", "origins": None, "dongs": N}
allr = []
for lag in (True, False):
    for corr, X in CORR.items():
        key = f"{'fill_lastyear' if lag else 'nolag'}|{corr}"
        r, cells = run(X, lag); out["origins"] = len(r)
        r.insert(0, "setting", key); allr.append(r)
        out[key] = summarize(r, cells)
        if corr == "s4":
            rw = ridge_wape(cells, "s4_lag_fill_lastyear" if lag else "s4")
            rr = r[r.origin.isin([str(weeks[o]) for o in rw])]
            out[key]["ridge_context"] = {"origins": len(rw), "ridge_mean": round(float(np.mean(list(rw.values()))) * 100, 3),
                                          "v2_mean_same": round(rr.wape_v2.mean() * 100, 3), "gate_mean_same": round(rr.wape_gate.mean() * 100, 3)}
        print(key, json.dumps(out[key], ensure_ascii=False, default=float), flush=True)
pd.concat(allr).to_csv(os.path.join(OUT, "by_origin.csv"), index=False, float_format="%.5f")
m = out["fill_lastyear|s4"]
c5 = {k: out[f"fill_lastyear|{k}"]["bootstrap_share_better"] for k in CORR}
out["rule_main_fill_lastyear_s4"] = {"1_mean_lower": bool(m["wape_mean"][1] < m["wape_mean"][0]), "2_bootstrap_ge_0.90": m["bootstrap_share_better"] >= 0.90,
                                     "3_blocks_won_ge_lost": m["blocks_13w"][0] >= m["blocks_13w"][2],
                                     "4_bootstrap_ge_0.80_in_3_of_4_corrections": sum(v >= 0.80 for v in c5.values()) >= 3, "corrections_bootstrap": c5}
out["rule_main_fill_lastyear_s4"]["pass"] = bool(all(v for k, v in out["rule_main_fill_lastyear_s4"].items() if k[0].isdigit()))
json.dump(out, open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
print(json.dumps(out["rule_main_fill_lastyear_s4"], default=float))
