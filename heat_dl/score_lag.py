"""Score DL v2 (ridge v2_final + MLP) and the holiday / recent-level features under the release lag
(config/dl_lag_plan.yaml). Uses 준혁 heat_ml/common/score_lag.py pieces (LagHistory, baseline_v2_lag, blend_at) so
baselines and lag history are identical to REPORT_2026-12-04.

python -m heat_dl.score_lag --out reports/dl_lag
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from heat_dl.s4 import Masked, S4Panel, common_416, spearman, topk
from heat_ml.common.release_lag import last_known_week
from heat_ml.common.score_lag import LagHistory, baseline_v2_lag, blend_at
from heat_ml.common.score_rule import COND, blocks, load_runs, mbb
from heat_ml.kr_calendar import CHUSEOK, OTHER_HOLIDAYS, SEOLLAL, week_end

ROOT = Path(__file__).resolve().parents[1]
H, LAMH = 13, 2.0
MODES = ("none", "fill_lastyear")
RIDGE = {"none": "heat_ml/common/runs/s4", "fill_lastyear": "heat_ml/common/runs/s4_lag_fill_lastyear"}
RIDGE4 = {"none": "heat_ml/common/runs/s4_lag_none_lvl4", "fill_lastyear": "heat_ml/common/runs/s4_lag_fill_lastyear_lvl4"}
MLP = {"none": "heat_dl/runs/s4_lag_none", "fill_lastyear": "heat_dl/runs/s4_lag_fill_lastyear"}
MLP_ORIG = "heat_dl/runs/s4_masked/forecasts"


def ridge_mats(path, dongs):
    out = {}
    for origin, f in load_runs(ROOT / path).items():
        out[origin] = f.pivot(index="h", columns="unit", values=f"{COND}|blend_aligned_level").reindex(columns=dongs).to_numpy("float64")
    return out


def mlp_mats(path, dongs):
    out = {}
    for p in sorted((ROOT / path).glob("c_mlp_*.csv.gz")):
        f = pd.read_csv(p, dtype={"unit": str}, parse_dates=["origin"])
        f["p"] = f[[c for c in f.columns if c.startswith("seed")]].mean(axis=1)
        out[f.origin.iloc[0]] = f.pivot(index="h", columns="unit", values="p").reindex(columns=dongs).to_numpy("float64")
    return out


class Holiday:
    """Per-dong holiday layer (2026-12-03 holiday.py, lam = 2): elasticities from S4 weeks <= the info end."""

    def __init__(self, M):
        W = M.weeks
        self.M, self.L = M, np.log(M.C)

        def wk(days):
            d = pd.DatetimeIndex(days)
            d = d[d.weekday < 5]
            return pd.Series(1, index=week_end(d)).groupby(level=0).sum().reindex(W, fill_value=0).to_numpy()
        self.kF = wk(SEOLLAL.union(CHUSEOK))
        self.kO = wk(OTHER_HOLIDAYS.difference(SEOLLAL.union(CHUSEOK)))
        self.hol = (self.kF + self.kO) > 0
        self.cache = {}

    def nb(self, t, limit):
        return [s for s in (t - 2, t - 1, t + 1, t + 2) if 0 <= s <= limit and not self.hol[s] and not self.M.mask[s]]

    def elasticities(self, e):
        if e in self.cache:
            return self.cache[e]
        out = {}
        for name, k in (("F", self.kF), ("O", self.kO)):
            num, den = np.zeros(self.L.shape[1]), 0.0
            for t in range(e + 1):
                if k[t] == 0 or self.M.mask[t] or (name == "O" and self.kF[t] > 0):
                    continue
                n = self.nb(t, e)
                if len(n) < 2:
                    continue
                num += (self.L[t] - self.L[n].mean(0)) * k[t]
                den += k[t] ** 2
            if den == 0:
                out[name] = np.zeros(self.L.shape[1])
                continue
            raw = num / den
            out[name] = (den * raw + LAMH * raw.mean()) / (den + LAMH)
        self.cache[e] = out
        return out

    def apply(self, o, P, e, last):
        E = self.elasticities(e)
        P = P.copy()
        LP = np.log(P)
        for h in range(H):
            t = o + 1 + h
            if t >= len(self.hol) or not self.hol[t]:
                continue
            idx = [s - o - 1 for s in (t - 2, t - 1, t + 1, t + 2) if o + 1 <= s <= o + H and s < len(self.hol) and not self.hol[s]]
            base = LP[idx].mean(0) if idx else np.log(last)
            P[h] = np.exp(base + E["F"] * self.kF[t] + E["O"] * self.kO[t])
        return P


def candidates(M, LH, HL, mode, dongs):
    R, R4, ML = ridge_mats(RIDGE[mode], dongs), ridge_mats(RIDGE4[mode], dongs), mlp_mats(MLP[mode], dongs)
    MO = mlp_mats(MLP_ORIG, dongs) if mode == "none" else {}
    out = {}
    for origin in R:
        o = int(M.weeks.get_loc(origin))
        e = int(M.weeks.get_loc(last_known_week(origin))) if mode != "none" else o
        X, _ = LH.at(o, mode)
        last = X[o]
        c = {"ridge": R[origin]}
        if origin in ML:
            c["DL v2 (ridge+MLP)"] = 0.5 * (R[origin] + ML[origin])
            c["MLP"] = ML[origin]
        if origin in MO:
            c["DL v2 (원래 MLP 파일)"] = 0.5 * (R[origin] + MO[origin])
        if origin in R4:
            c["ridge 4주수준"] = R4[origin]
            if origin in ML:
                c["DL v2 4주수준"] = 0.5 * (R4[origin] + ML[origin])
            touched = M.mask[max(0, e - 3):e + 1].any()                   # reference only (guard chosen post hoc)
            c["ridge 4주수준(이상구간 직후 제외)"] = R[origin] if touched else R4[origin]
        for k in [k for k in c if k in ("ridge", "DL v2 (ridge+MLP)", "ridge 4주수준", "DL v2 4주수준")]:
            c[k + " +휴일"] = HL.apply(o, c[k], e, last)
        out[o] = c
    return out


def level_rows(M, LH, cands, mode, v2):
    rows = []
    for o, F in v2.items():
        if o not in cands:
            continue
        t = np.arange(o + 1, o + H + 1)
        Y = M.W[t]
        notr = ~np.isin(M.dongs, list(M.transfer_affected(o, H)))
        sel = (~M.mask[t])[:, None] & notr[None, :] & np.isfinite(F)
        for name, P in {"baseline_v2": F, **cands[o]}.items():
            rows.append({"mode": mode, "origin": M.weeks[o], "candidate": name,
                         "wape": 100 * float(np.abs(Y - P)[sel].sum() / Y[sel].sum())})
    return rows


def emerging_rows(M, LH, cands, mode):
    rows = []
    for o in M.origins(H):
        g, _ = M.truth(o, H)
        X, e = LH.at(o, mode)
        km = ~np.isin(M.kdongs, list(M.transfer_affected(o, H)))
        tt = topk(g[km])
        preds = {"blend": blend_at(M, X, e, o)}
        for name, P in cands.get(o, {}).items():
            preds[name] = M.predicted_change(o, H, P)
        for name, p in preds.items():
            rows.append({"mode": mode, "origin": M.weeks[o], "candidate": name,
                         "P@10": len(topk(p[km]) & tt) / len(tt), "spearman": spearman(p[km], g[km])})
    return rows


def wape416(M, cands, mode):
    c416 = np.isin(M.dongs, common_416())
    rows = []
    for o in M.origins(H):
        t = np.arange(o + 1, o + H + 1)
        wm = ~M.mask[t]
        Y = M.W[t][wm][:, c416]
        for name, P in cands.get(o, {}).items():
            rows.append({"mode": mode, "origin": M.weeks[o], "candidate": name,
                         "wape416": 100 * float(np.abs(P[wm][:, c416] - Y).sum() / Y.sum())})
    return rows


def compare(tab, col, a, b, lower_better):
    """a beats b? same three checks as score_lag.judge_level / conditions 1-3."""
    p = tab.pivot_table(index="origin", columns="candidate", values=col)[[a, b]].dropna()
    d = (p[b] - p[a]).to_numpy() if lower_better else (p[a] - p[b]).to_numpy()
    lo, hi, share = mbb(d)
    bl = blocks(list(p.index), d)
    return {"n": len(d), a: round(float(p[a].mean()), 4), b: round(float(p[b].mean()), 4),
            "better_equal_worse": [int((d > 1e-9).sum()), int((abs(d) <= 1e-9).sum()), int((d < -1e-9).sum())],
            "blocks": bl, "boot_share": round(share, 3), "pass": bool(d.mean() > 0 and share >= 0.90 and bl[0] >= bl[2])}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "reports/dl_lag")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    s4 = S4Panel()
    M = Masked(s4)
    LH, HL = LagHistory(M), Holiday(M)
    lv, em, w4 = [], [], []
    for mode in MODES:
        cands = candidates(M, LH, HL, mode, M.dongs)
        v2, _ = baseline_v2_lag(M, LH, mode)
        lv += level_rows(M, LH, cands, mode, v2)
        em += emerging_rows(M, LH, cands, mode)
        w4 += wape416(M, cands, mode)
    lv, em, w4 = pd.DataFrame(lv), pd.DataFrame(em), pd.DataFrame(w4)
    for name, t in (("level_by_origin", lv), ("emerging_by_origin", em), ("wape416_by_origin", w4)):
        t.to_csv(args.out / f"{name}.csv", index=False, encoding="utf-8-sig")
    table = pd.concat([lv.groupby(["candidate", "mode"]).wape.agg(["mean", "count"]).rename(columns={"mean": "수준WAPE40", "count": "n40"}),
                       w4.groupby(["candidate", "mode"]).wape416.mean().rename("WAPE34_416"),
                       em.groupby(["candidate", "mode"])[["P@10", "spearman"]].mean()], axis=1).round(4)
    table.to_csv(args.out / "summary_table.csv", encoding="utf-8-sig")
    J = {}
    feats = [("DL v2 (ridge+MLP)", "ridge"), ("ridge +휴일", "ridge"), ("DL v2 (ridge+MLP) +휴일", "DL v2 (ridge+MLP)"),
             ("ridge 4주수준", "ridge"), ("DL v2 4주수준", "DL v2 (ridge+MLP)"), ("ridge 4주수준 +휴일", "ridge +휴일"),
             ("DL v2 4주수준 +휴일", "DL v2 (ridge+MLP) +휴일"), ("ridge 4주수준(이상구간 직후 제외)", "ridge")]
    for mode in MODES:
        L, E, W4 = lv[lv["mode"].eq(mode)], em[em["mode"].eq(mode)], w4[w4["mode"].eq(mode)]
        j = {"level_vs_baseline_v2": {c: compare(L, "wape", c, "baseline_v2", True) for c in L.candidate.unique() if c != "baseline_v2"},
             "level_feature": {f"{a} vs {b}": compare(L, "wape", a, b, True) for a, b in feats if a in set(L.candidate)},
             "wape416_feature": {f"{a} vs {b}": compare(W4, "wape416", a, b, True) for a, b in feats if a in set(W4.candidate)},
             "emerging_vs_blend": {}, "emerging_vs_ridge": {}}
        for c in E.candidate.unique():
            if c == "blend":
                continue
            r = compare(E, "P@10", c, "blend", False)
            p = E.pivot_table(index="origin", columns="candidate", values="spearman")
            r["spearman_diff"] = round(float((p[c] - p["blend"]).mean()), 4)
            r["cond1_4"] = bool(r["pass"] and r["spearman_diff"] >= -0.01)
            j["emerging_vs_blend"][c] = r
            if c != "ridge":
                j["emerging_vs_ridge"][c] = compare(E, "P@10", c, "ridge", False)
        J[mode] = j
    (args.out / "summary.json").write_text(json.dumps(J, ensure_ascii=False, indent=1), encoding="utf-8")
    pd.set_option("display.width", 220)
    print(table.to_string())


if __name__ == "__main__":
    main()
