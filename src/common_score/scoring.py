"""Common scoring as a function library (config/common_scoring.yaml). Built on 준혁 heat_ml/common/score_lag.py.

Pass candidate forecasts, get the agreed metrics per origin. Dong sets, release lag and the transfer / source-step
exclusions are handled inside, so every caller scores the same way.

    from src.common_score.scoring import Scorer
    S = Scorer(jc="<junhyeok-common checkout>", peaks="B_peaks_explained.csv", source="diagnose_source_change.json")
    ridge = S.load_dir(S.jc / "heat_ml/common/runs/s4_lag_fill_lastyear", col=COND + "|blend_aligned_level")
    mine = S.load_dir("heat_ml/<model>/runs/s4_lag_fill_lastyear")          # common file format, last column
    em = S.score_emerging({"ridge v2_final": ridge, "mine": mine}, "fill_lastyear", types=type_table)
    lv = S.score_level({"ridge v2_final": ridge, "mine": mine}, "fill_lastyear", types=type_table)
    S.judge(em, "fill_lastyear", "mine", "ridge v2_final", "P@10_clean", higher=True, margin=0.02, sp="spearman_clean")

Candidates: {name: {origin: (13 x 424) daily-mean forecasts for weeks o+1..o+13, columns in S.dongs order}}; origin is
a pd.Timestamp (origin week end) or the week index. Origins a candidate lacks are skipped for that candidate.
Types (optional, for slicing): a mapping unit -> type, or a DataFrame with columns unit, type and optionally origin
(types that change per origin). Rows with type "all" are the Seoul-wide scores; type rows are extra.
재현 data/processed/types/cause_types_by_origin.csv works after .rename(columns={"ctype": "type"}).
Check: src/common_score/check_scoring.py (Seoul-wide numbers unchanged, type rows add up to the Seoul-wide rows).
"""
import json, sys
from datetime import timedelta
from pathlib import Path
import numpy as np
import pandas as pd

H, LAM, XG = 13, 4, 0.40
MODES = ("fill_lastyear", "none")


class Scorer:
    def __init__(self, jc, peaks, source, steps=None):
        self.jc = Path(jc)
        if str(self.jc) not in sys.path:
            sys.path.insert(0, str(self.jc))
        import heat_ml.common.score_lag as SL
        from heat_dl.s4 import LAG, Masked, S4Panel, spearman, topk
        from heat_ml.common.score_rule import blocks, load_runs, mat, mbb
        from heat_ml.common.release_lag import last_known_week
        from src.gt_refine.panel import holiday_ref_week
        self.SL, self.LAG, self.spearman, self.topk = SL, LAG, spearman, topk
        self._blocks, self._load_runs, self._mat, self._mbb, self._lkw = blocks, load_runs, mat, mbb, last_known_week
        self.s4 = S4Panel(); self.M = M = Masked(self.s4)
        self.units = list(self.s4.units); self.jcols = [self.units.index(d) for d in M.dongs]
        self.LH = SL.LagHistory(M); self.dongs = np.array(M.dongs); self.weeks = M.weeks; self.n = len(self.weeks)
        widx = {w: i for i, w in enumerate(self.weeks)}
        self._ref = lambda t: widx[pd.Timestamp(holiday_ref_week((self.weeks[t] - timedelta(days=6)).date())) + timedelta(days=6)]
        self._m23 = M.W[[i for i, w in enumerate(self.weeks) if w.year == 2023]].mean(0)
        # dong exclusions
        self.SRC39 = set(json.load(open(source, encoding="utf-8"))["2025-09_step_dongs_over_20pct"])
        assert len(self.SRC39) == 39, len(self.SRC39)
        if steps is None:
            steps = self.jc / "data/processed/steps/steps.csv"
            if not steps.exists():
                steps = Path(__file__).resolve().parents[2] / "data/processed/steps/steps.csv"
        st = pd.read_csv(steps, dtype={"dong": str})
        self.STEPS = [(pd.Timestamp(w) + timedelta(days=6), d) for w, d, k in zip(st.week, st.dong, st.kind) if k in ("single", "pair")]
        pk = pd.read_csv(peaks, dtype={"unit": str})
        pk = pk[pk.explained_by.isin(["설명 안 됨", "2025-09 자료 변경 전후(행사 아님)"])]
        self.SPIKE = {}
        for d, u in zip(pd.to_datetime(pk.date), pk.unit):
            self.SPIKE.setdefault(d + timedelta(days=(6 - d.weekday()) % 7), set()).add(u)
        self._lv_cache = {}

    # ---- helpers ---------------------------------------------------------------------------------------------------
    def load_dir(self, path, col=None, prefix="ridge"):
        """{origin: (13 x 424)} from per-origin files <prefix>_<origin>.csv.gz (common format; last column if col is None)."""
        R = self._load_runs(Path(path), prefix)
        return {o: self._mat(d, col or d.columns[-1], self.units)[:, self.jcols] for o, d in R.items()}

    def _get(self, cand, o):
        v = cand.get(self.weeks[o])
        return cand.get(o) if v is None else v

    def window(self, o):
        return self.weeks[max(0, o - self.LAG - 12)], self.weeks[min(self.n - 1, o + H)]

    def excl(self, o, rows):
        """dongs to drop at origin o: base (transfer + source-step if the window reaches 2025-09), steps, spikes."""
        lo, hi = self.window(o)
        base = set(self.M.transfer_affected(o, H)) | (self.SRC39 if hi >= pd.Timestamp("2025-09-01") else set())
        stp = {d for w, d in self.STEPS if lo <= w <= hi}
        spk = set().union(*[self.SPIKE.get(self.weeks[t], set()) | self.SPIKE.get(self.weeks[t - self.LAG], set()) for t in rows]) if rows else set()
        return base, stp, spk

    def _types(self, types, o, dongs):
        """type label per dong in `dongs` at origin o (None if no types given; unknown dongs get NaN)."""
        if types is None:
            return None
        if isinstance(types, pd.DataFrame):
            t = types
            if "origin" in t.columns:
                t = t[pd.to_datetime(t.origin) == self.weeks[o]]
            types = dict(zip(t.unit.astype(str), t["type"]))
        return np.array([types.get(str(d), np.nan) for d in dongs], dtype=object)

    # ---- built-in level forecasts -----------------------------------------------------------------------------------
    def builtin_level(self, mode):
        """{origin index: dict(baseline_v2, gate x=0.40 (13 x 424, NaN on masked weeks), past_wape, train, switched)}."""
        if mode in self._lv_cache:
            return self._lv_cache[mode]
        M, LAG, weeks = self.M, self.LAG, self.weeks
        L = {}
        for o in range(LAG + 12, self.n - H):
            T = [t for t in range(o + 1, o + H + 1) if not M.mask[t]]
            if not T:
                continue
            X, e = self.LH.at(o, mode)
            L[o] = dict(M=np.nanmean(X[e - 12:e + 1], axis=0), LY=M.C[[self._ref(t) for t in T]], Y=M.W[T], T=T,
                        LYM=M.C[o - 12 - LAG:o + 1 - LAG].mean(0))
        ev = [o for o in L if sum(p + H <= o for p in L) >= 10]
        out = {}
        for o in ev:
            a = int(weeks.get_loc(self._lkw(weeks[o]))) if mode != "none" else o
            tr = [p for p in L if p + H <= a]
            def fitw(key):
                D = np.vstack([(L[p]["LY"] - L[p][key]) / self._m23 for p in tr]); E = np.vstack([(L[p]["Y"] - L[p]["M"]) / self._m23 for p in tr])
                num, S = (D * E).sum(0), (D ** 2).sum(0); cg = num.sum() / S.sum()
                return cg + S / (S + LAM * np.median(S)) * (num / S - cg)
            w, w2 = fitw("M"), fitw("LYM")
            ae = sum(np.abs(L[p]["Y"] - (L[p]["M"] + w * (L[p]["LY"] - L[p]["M"]))).sum(0) for p in tr)
            ys = sum(L[p]["Y"].sum(0) for p in tr)
            d = L[o]; lr = np.log(d["M"] / d["LYM"]); g = np.abs(lr - np.median(lr)) > XG
            B = np.full((H, len(self.dongs)), np.nan); G = B.copy()
            for k, t in enumerate(d["T"]):
                b = d["M"] + w * (d["LY"][k] - d["M"])
                s = d["M"] * (d["LY"][k] / d["LYM"]) ** np.clip(w2, 0, 1.5)
                B[t - o - 1] = b; G[t - o - 1] = np.where(g, s, b)
            out[o] = dict(baseline_v2=B, gate=G, past_wape=ae / ys, train=len(tr), switched=float(g.mean()))
        self._lv_cache[mode] = out
        return out

    # ---- emerging ----------------------------------------------------------------------------------------------------
    def score_emerging(self, cands, mode, types=None, blend=True):
        """Per origin x candidate: P@10 on clean / clean_no_steps / clean_no_spikes / old sets, spearman on clean.
        With types: per type, how many of the Seoul-wide true / predicted top 10% (clean set) fall in that type, hits,
        and the spearman inside the type. 'blend' (the old baseline) is added when blend=True."""
        M, rows = self.M, []
        for o in M.origins(H):
            origin = self.weeks[o]; g, _ = M.truth(o, H); S = M.scored_weeks(o, H)
            preds = {}
            if blend:
                X, e = self.LH.at(o, mode)
                preds["blend"] = self.SL.blend_at(M, X, e, o)
            for k, c in cands.items():
                v = self._get(c, o)
                if v is not None:
                    preds[k] = M.predicted_change(o, H, v)
            base, stp, spk = self.excl(o, S)
            sets = {"clean": ~np.isin(M.kdongs, list(base)), "clean_no_steps": ~np.isin(M.kdongs, list(base | stp)),
                    "clean_no_spikes": ~np.isin(M.kdongs, list(base | spk)), "old": ~np.isin(M.kdongs, list(M.transfer_affected(o, H)))}
            ty = self._types(types, o, M.kdongs)
            for name, p in preds.items():
                r = {"mode": mode, "origin": origin, "candidate": name, "type": "all"}
                for sn, km in sets.items():
                    tt = self.topk(g[km]); r[f"P@10_{sn}"] = len(self.topk(p[km]) & tt) / len(tt)
                    r[f"n_{sn}"] = int(km.sum())
                r["spearman_clean"] = self.spearman(p[sets["clean"]], g[sets["clean"]])
                rows.append(r)
                if ty is None:
                    continue
                km = sets["clean"]; idx = np.flatnonzero(km)
                tt, pp = self.topk(g[km]), self.topk(p[km])      # positions within the clean set
                for tname in sorted({x for x in ty[km] if isinstance(x, str)}):
                    inn = {i for i, j in enumerate(idx) if ty[j] == tname}
                    sel = km & (ty == tname)
                    rows.append({"mode": mode, "origin": origin, "candidate": name, "type": tname, "n_clean": int(sel.sum()),
                                 "true_top": len(tt & inn), "pred_top": len(pp & inn), "hits": len(tt & pp & inn),
                                 "spearman_clean": self.spearman(p[sel], g[sel]) if sel.sum() >= 3 else np.nan})
        return pd.DataFrame(rows)

    # ---- level -------------------------------------------------------------------------------------------------------
    def score_level(self, cands, mode, types=None, builtin=True):
        """Per origin x candidate: e13 median (main), share e13 <= 10%, weekly WAPE, confidence tiers (flagged = top 15%
        by past baseline_v2 weekly WAPE). With types: e13 median, share <= 10% and weekly WAPE per type.
        baseline_v2 and gate x=0.40 are added when builtin=True."""
        M, rows = self.M, []
        LV = self.builtin_level(mode)
        for o, d in LV.items():
            origin = self.weeks[o]; t = np.arange(o + 1, o + H + 1); Y = M.W[t]; sc = [int(x) for x in t if not M.mask[x]]
            base, _, _ = self.excl(o, sc)
            keep = ~np.isin(self.dongs, list(base))
            flag = d["past_wape"] >= np.quantile(d["past_wape"][keep], 0.85)
            cs = {"baseline_v2": d["baseline_v2"], "gate x=0.40": d["gate"]} if builtin else {}
            for k, c in cands.items():
                v = self._get(c, o)
                if v is not None:
                    cs[k] = v
            old = ~np.isin(self.dongs, list(M.transfer_affected(o, H)))
            ty = self._types(types, o, self.dongs)
            sel = (~M.mask[t])[:, None] & np.isfinite(d["baseline_v2"])
            Ym = np.where(sel, Y, np.nan)
            for name, P in cs.items():
                Pm = np.where(sel, P, np.nan)
                e13 = np.abs(np.nansum(Ym, 0) - np.nansum(Pm, 0)) / np.nansum(Ym, 0)
                wk = lambda j: 100 * float(np.nansum(np.abs(Ym - Pm)[:, j]) / np.nansum(Ym[:, j]))
                rows.append({"mode": mode, "origin": origin, "candidate": name, "type": "all", "e13_median": float(np.median(e13[keep])),
                             "e13_within_10": float((e13[keep] <= 0.10).mean()), "wape_weekly": wk(keep), "wape_weekly_old": wk(old),
                             "e13_median_trusted": float(np.median(e13[keep & ~flag])), "e13_median_flagged": float(np.median(e13[keep & flag])),
                             "wape_trusted": wk(keep & ~flag), "wape_flagged": wk(keep & flag), "n_dongs": int(keep.sum()),
                             "gate_switched": d["switched"] if name.startswith("gate") else np.nan})
                if ty is None:
                    continue
                for tname in sorted({x for x in ty[keep] if isinstance(x, str)}):
                    j = keep & (ty == tname)
                    rows.append({"mode": mode, "origin": origin, "candidate": name, "type": tname, "e13_median": float(np.median(e13[j])),
                                 "e13_within_10": float((e13[j] <= 0.10).mean()), "wape_weekly": wk(j), "n_dongs": int(j.sum())})
        return pd.DataFrame(rows)

    # ---- judgement ---------------------------------------------------------------------------------------------------
    def judge(self, df, mode, cand, champ, col, higher, margin=0.0, sp=None):
        """Agreed replacement rule on Seoul-wide rows: mean (>= margin if given, else > 0), moving block bootstrap share
        >= 0.90, 13-week blocks won >= lost, and spearman not lower by more than 0.01 when sp is given."""
        df = df[df["type"].eq("all")] if "type" in df else df
        p = df[df["mode"].eq(mode)].pivot_table(index="origin", columns="candidate", values=[col] + ([sp] if sp else [])).dropna()
        if cand not in p[col] or champ not in p[col]:
            return None
        d = (p[col][cand] - p[col][champ]).to_numpy() * (1 if higher else -1)
        lo, hi, share = self._mbb(d); bl = self._blocks(list(p.index), d)
        r = {"origins": len(d), "mean": [round(float(p[col][cand].mean()), 4), round(float(p[col][champ].mean()), 4)],
             "diff": round(float(d.mean()), 4), "origins_better_equal_worse": [int((d > 1e-9).sum()), int((abs(d) <= 1e-9).sum()), int((d < -1e-9).sum())],
             "blocks": list(bl), "bootstrap_share": round(share, 3),
             "checks": {"1_mean": bool(d.mean() >= margin) if margin else bool(d.mean() > 0), "2_bootstrap>=0.90": bool(share >= 0.90), "3_blocks": bool(bl[0] >= bl[2])}}
        if sp:
            r["checks"]["4_spearman"] = bool((p[sp][cand] - p[sp][champ]).mean() >= -0.01)
        r["replaces"] = all(r["checks"].values())
        return r


def by_type_table(em=None, lv=None):
    """Pooled type report: emerging hits / true_top summed over origins (with counts), level means over origins."""
    out = {}
    if em is not None and "hits" in em:
        e = em[em["type"].ne("all")].groupby(["mode", "type", "candidate"])[["true_top", "pred_top", "hits", "n_clean"]].sum()
        e["hit_rate"] = e["hits"] / e["true_top"].where(e["true_top"] > 0)
        e["spearman_clean"] = em[em["type"].ne("all")].groupby(["mode", "type", "candidate"])["spearman_clean"].mean()
        out["emerging"] = e.reset_index()
    if lv is not None:
        out["level"] = lv[lv["type"].ne("all")].groupby(["mode", "type", "candidate"])[["e13_median", "e13_within_10", "wape_weekly", "n_dongs"]] \
            .mean().reset_index()
    return out
