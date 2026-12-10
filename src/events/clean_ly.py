"""실험 2: 정리한 작년 값으로 baseline_v2 (config/exp2_clean_ly_plan.yaml). 2026-12-10 재현.

python -m src.events.clean_ly --jc <junhyeok-common 체크아웃(재민 src/common_score, steps.csv 포함)>
재민 Scorer.builtin_level의 baseline_v2 식을 그대로 옮기고, LY·LYM만 정리한 이력 C_clean에서 가져온다.
출력: reports/exp2_clean_ly/ (judge.json, level.csv, diag.json), heat_ml/clean_ly/runs/s4_lag_fill_lastyear/
"""
import argparse
import json
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CLEAN = ("같은 동 행사", "이웃 동 행사", "벚꽃 기간")
H, LAM = 13, 4


ONE_OFF = ("kopis", "football_special", "baseball_special", "rally")


def clean_factors(S, oneoff=False):
    """factor[t, j] = 정리한 주 일평균 / 원래 주 일평균.
    oneoff=True (사후 점검, 판정에 안 씀): 같은 동의 일회성 행사(공연, A매치·특별 경기, 집회)로 튄 날만 정리하고
    해마다 비슷한 때 반복되는 야구·K리그 시즌, 연례 축제, 벚꽃, 이웃 동 행사는 그대로 둔다."""
    pk = pd.read_csv(ROOT / "reports/events_jh/B_peaks_explained.csv", dtype={"unit": str}, parse_dates=["date"])
    pk = pk.loc[pk.explained_by.isin(CLEAN) & pk.ratio.gt(1)]
    if oneoff:
        ev = pd.read_csv(ROOT / "data/processed/events/event_days.csv", dtype={"unit": str}, parse_dates=["date"], encoding="utf-8-sig")
        ev["oneoff"] = ev.category.str.startswith(ONE_OFF)
        allone = ev.groupby(["date", "unit"]).oneoff.all()
        pk = pk.loc[pk.explained_by.eq("같은 동 행사")]
        pk = pk.loc[[bool(allone.get((d, u), False)) for d, u in zip(pk.date, pk.unit)]]
    pk["week_end"] = pk.date + pd.to_timedelta((6 - pk.date.dt.weekday) % 7, unit="D")
    g = pk.groupby(["week_end", "unit"]).ratio.agg(["size", "sum"])
    F = np.ones((S.n, len(S.dongs)))
    widx = {w: i for i, w in enumerate(S.weeks)}
    didx = {d: j for j, d in enumerate(S.dongs)}
    for (w, u), r in g.iterrows():
        if w in widx and u in didx:
            F[widx[w], didx[u]] = 7.0 / (7 - r["size"] + r["sum"])
    return F


def baseline(S, mode, F):
    """Scorer.builtin_level의 baseline_v2, LY·LYM에 정리 배수(공개 주 4주 전까지)를 곱한 버전과 원래 버전, 둘 다."""
    M, LAG, weeks = S.M, S.LAG, S.weeks
    L = {}
    for o in range(LAG + 12, S.n - H):
        T = [t for t in range(o + 1, o + H + 1) if not M.mask[t]]
        if not T:
            continue
        X, e = S.LH.at(o, mode)
        a = int(weeks.get_loc(S._lkw(weeks[o]))) if mode != "none" else o
        Fo = F.copy()
        Fo[a - 3:] = 1.0                                  # 공개 주 4주 전까지만 정리
        Cc = M.C * Fo
        refs = [S._ref(t) for t in T]
        L[o] = dict(M=np.nanmean(X[e - 12:e + 1], axis=0), T=T, Y=M.W[T],
                    LY=M.C[refs], LYM=M.C[o - 12 - LAG:o + 1 - LAG].mean(0),
                    LYc=Cc[refs], LYMc=Cc[o - 12 - LAG:o + 1 - LAG].mean(0),
                    cleaned=(Fo[refs] < 1))
    ev = [o for o in L if sum(p + H <= o for p in L) >= 10]
    out = {}
    for o in ev:
        a = int(weeks.get_loc(S._lkw(weeks[o]))) if mode != "none" else o
        tr = [p for p in L if p + H <= a]
        res = {}
        for tag, ly in (("orig", "LY"), ("clean", "LYc")):
            D = np.vstack([(L[p][ly] - L[p]["M"]) / S._m23 for p in tr])
            E = np.vstack([(L[p]["Y"] - L[p]["M"]) / S._m23 for p in tr])
            num, Sq = (D * E).sum(0), (D ** 2).sum(0)
            cg = num.sum() / Sq.sum()
            w = cg + Sq / (Sq + LAM * np.median(Sq)) * (num / Sq - cg)
            d = L[o]
            B = np.full((H, len(S.dongs)), np.nan)
            for k, t in enumerate(d["T"]):
                B[t - o - 1] = d["M"] + w * (d[ly][k] - d["M"])
            res[tag] = (B, w)
        cl = np.zeros((H, len(S.dongs)), bool)
        for k, t in enumerate(L[o]["T"]):
            cl[t - o - 1] = L[o]["cleaned"][k]
        out[o] = dict(orig=res["orig"][0], clean=res["clean"][0], w_orig=res["orig"][1], w_clean=res["clean"][1], cleaned=cl)
    return out


def shape(M, o, P):
    t = np.arange(o + 1, o + H + 1)
    ok = ~M.mask[t]
    if ok.sum() < 6:
        return np.nan, np.nan
    F, Y = P[ok], M.W[t][ok]
    g = np.isfinite(F).all(0) & np.isfinite(Y).all(0) & (Y > 0).all(0) & (F > 0).all(0)
    lf, ly = np.log(F[:, g]), np.log(Y[:, g])
    a, b = lf - lf.mean(0), ly - ly.mean(0)
    cor = (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0) + 1e-12)
    return float(np.median(lf.std(0) / ly.std(0))), float(np.nanmedian(cor))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jc", type=Path, required=True)
    ap.add_argument("--oneoff", action="store_true", help="사후 점검: 일회성 행사만 정리")
    a = ap.parse_args()
    sys.path.insert(0, str(a.jc))
    from src.common_score.scoring import Scorer
    S = Scorer(jc=a.jc, peaks=ROOT / "reports/events_jh/B_peaks_explained.csv",
               source=ROOT / "data/processed/diagnose_source_change.json")
    F = clean_factors(S, a.oneoff)
    out = baseline(S, "fill_lastyear", F)
    LV = S.builtin_level("fill_lastyear")
    same = max(float(np.nanmax(np.abs(out[o]["orig"] - LV[o]["baseline_v2"]))) for o in out)
    cand = {"baseline_v2_clean_ly": {S.weeks[o]: d["clean"] for o, d in out.items()}}
    lv = S.score_level(cand, "fill_lastyear")
    judge = S.judge(lv, "fill_lastyear", "baseline_v2_clean_ly", "baseline_v2", "e13_median", False, 0.0005)

    # 작년 행사 주(정리한 날이 LY에 있던 동·주)만의 e13 비슷한 값: 그 칸들의 |합 차이| / 합
    M = S.M
    num = {"orig": 0.0, "clean": 0.0}
    den, cells = 0.0, 0
    amp = {"orig": [], "clean": []}
    cor = {"orig": [], "clean": []}
    for o, d in out.items():
        t = np.arange(o + 1, o + H + 1)
        Y = M.W[t]
        m = d["cleaned"] & np.isfinite(d["orig"])
        cells += int(m.sum())
        den += float(Y[m].sum())
        for tag in ("orig", "clean"):
            num[tag] += float(np.abs(Y[m] - d[tag][m]).sum())
            s1, s2 = shape(M, o, d[tag])
            amp[tag].append(s1)
            cor[tag].append(s2)
    diag = {
        "check_orig_equals_scorer_baseline_v2_maxabs": same,
        "dong_weeks_cleaned_total": int((F < 1).sum()),
        "ly_event_cells_scored": cells,
        "ly_event_weeks_wape": {k: round(100 * v / den, 3) for k, v in num.items()} if den else None,
        "amplitude_ratio": {k: round(float(np.nanmean(v)), 3) for k, v in amp.items()},
        "shape_corr": {k: round(float(np.nanmean(v)), 3) for k, v in cor.items()},
        "w_median": {k: round(float(np.median(np.concatenate([d["w_" + k] for d in out.values()]))), 3) for k in ("orig", "clean")},
    }
    rep = ROOT / ("reports/exp2_clean_ly/oneoff_posthoc" if a.oneoff else "reports/exp2_clean_ly")
    rep.mkdir(parents=True, exist_ok=True)
    lv.to_csv(rep / "level.csv", index=False)
    (rep / "judge.json").write_text(json.dumps(judge, ensure_ascii=False, indent=1, default=str))
    (rep / "diag.json").write_text(json.dumps(diag, ensure_ascii=False, indent=1, default=str))
    d = ROOT / ("heat_ml/clean_ly_oneoff/runs/s4_lag_fill_lastyear" if a.oneoff else "heat_ml/clean_ly/runs/s4_lag_fill_lastyear")
    d.mkdir(parents=True, exist_ok=True)
    for o, v in out.items():
        wk = pd.date_range(S.weeks[o] + timedelta(weeks=1), periods=H, freq="W-SUN")
        f = pd.DataFrame(v["clean"], columns=S.dongs).assign(week_end=wk, h=range(1, H + 1)).melt(
            id_vars=["week_end", "h"], var_name="unit", value_name="pred")
        f.insert(0, "origin", S.weeks[o])
        f.to_csv(d / f"ridge_{S.weeks[o].date()}.csv.gz", index=False, compression="gzip")
    print(json.dumps(judge, ensure_ascii=False, default=str))
    print(json.dumps(diag, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
