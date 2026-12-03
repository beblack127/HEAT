"""'작년 같은 주'에 얼마나 기대도 되는가 (재현, 2026-12-04, 보고용).

작년 같은 주 = 364일 전(요일 같음), 설·추석 ±1주는 작년 명절 주에 맞춤(heat_ml.festival.counterpart). 챔피언이 쓰는 정의 그대로.
A. 반복성: 동·주마다 편차 d_t = log 값 − 앞뒤 6주(13주) 평균. d_t를 작년 같은 주 편차로 설명되는지 (기울기·상관), 주 종류별.
   주 종류: 명절(설·추석 ±1주) / 평일 공휴일 / 학기 시작·종강(±1주) / 보통 주.  서울 전체 합계도 같이.
B. 챔피언 예측 경로에서 작년 모양 비중 k(0~1)를 바꿀 때 WAPE, 목표 주 종류별 (m=0.5 고정, 다시 학습 안 함)
C. 동별 k: 앞쪽 시점(목표 끝 < 2024-10-27)에서 동마다 기울기를 구하고 전체 값 쪽으로 당겨(EB) 나머지 시점에서 평가
D. 튀는 주(peak): 앞뒤 4주 중앙값보다 25% 이상 높은 주(명절·이상 구간 제외). 개수, 다음 해 반복 비율, 챔피언 오차 중 몫, 작년 튄 주를 복사한 오차
"""
import glob
import json

import numpy as np
import pandas as pd

from heat_dl.s4 import Masked, S4Panel
from heat_ml.festival import counterpart, festival_offset
from heat_ml.kr_calendar import FALL_START, HOLIDAYS, SEMESTER_START, TERM_WEEKS, week_end

C_ = "ridge|base_lag0_aligned+holiday+festival_sens+semester+semester_amp"
CUT = pd.Timestamp("2024-10-27")


def week_types(weeks):
    hol = set(pd.DatetimeIndex(week_end(HOLIDAYS[HOLIDAYS.weekday < 5])))
    starts = list(week_end(SEMESTER_START)) + list(week_end(FALL_START))
    sem = set()
    for s in starts:
        for k in (-1, 0, 1, TERM_WEEKS - 1, TERM_WEEKS, TERM_WEEKS + 1):
            sem.add(s + pd.Timedelta(weeks=k))
    out = []
    for w in weeks:
        if festival_offset(w) is not None:
            out.append("명절")
        elif w in hol:
            out.append("평일 공휴일")
        elif w in sem:
            out.append("학기 시작·종강")
        else:
            out.append("보통 주")
    return np.array(out)


def main():
    panel = S4Panel(); M = Masked(panel)
    W = pd.DatetimeIndex(M.weeks); widx = {w: i for i, w in enumerate(W)}
    L = np.log(M.C); bad = M.mask
    kind = week_types(W)
    keep = M.keep
    res = {}
    # ---------- A ----------
    D = np.full_like(L, np.nan)
    for t in range(6, M.n - 6):
        win = [j for j in range(t - 6, t + 7) if not bad[j]]
        if bad[t] or len(win) < 9:
            continue
        D[t] = L[t] - np.nanmean(L[win], 0)
    seoul = np.log(np.nansum(M.C, 1))
    DS = np.full(M.n, np.nan)
    for t in range(6, M.n - 6):
        win = [j for j in range(t - 6, t + 7) if not bad[j]]
        if not bad[t] and len(win) >= 9:
            DS[t] = seoul[t] - seoul[win].mean()
    A, AS = {}, {}
    pairs = [(t, widx.get(counterpart(W[t]))) for t in range(M.n)]
    pairs = [(t, p) for t, p in pairs if p is not None and np.isfinite(D[t]).any() and np.isfinite(D[p]).any()]
    for k in ["명절", "평일 공휴일", "학기 시작·종강", "보통 주"]:
        if not any(kind[t] == k for t, p in pairs):
            A[k] = {"weeks": 0}; continue
        x = np.concatenate([D[p][keep] for t, p in pairs if kind[t] == k]); y = np.concatenate([D[t][keep] for t, p in pairs if kind[t] == k])
        m = np.isfinite(x) & np.isfinite(y)
        xs = np.array([DS[p] for t, p in pairs if kind[t] == k]); ys = np.array([DS[t] for t, p in pairs if kind[t] == k])
        ms = np.isfinite(xs) & np.isfinite(ys)
        A[k] = {"weeks": int(sum(kind[t] == k for t, p in pairs)), "slope": round(float(np.polyfit(x[m], y[m], 1)[0]), 3),
                "corr": round(float(np.corrcoef(x[m], y[m])[0, 1]), 3), "typical_dev_%": round(float(100 * np.std(y[m])), 1)}
        if ms.sum() > 3:
            AS[k] = {"slope": round(float(np.polyfit(xs[ms], ys[ms], 1)[0]), 3), "corr": round(float(np.corrcoef(xs[ms], ys[ms])[0, 1]), 3),
                     "typical_dev_%": round(float(100 * np.std(ys[ms])), 1)}
    res["A_dong_level"] = A; res["A_seoul_total"] = AS
    # ---------- B, C ----------
    recs = []
    dcol = list(M.dongs)
    for f in sorted(glob.glob("heat_ml/common/runs/s4/ridge_*.csv.gz")):
        d = pd.read_csv(f, dtype={"unit": str}, parse_dates=["origin"])
        o = widx[d.origin.iloc[0]]
        d = d[d.unit.isin(set(M.kdongs))].sort_values(["unit", "h"])
        n = d.unit.nunique()
        recs.append(dict(o=o, end=W[o + 13], units=d.unit.unique(), Y=d.y.to_numpy().reshape(n, 13),
                         R=np.log(d[f"{C_}|standalone"].to_numpy().reshape(n, 13)), S=np.log(d["seasonal_aligned_level"].to_numpy().reshape(n, 13)),
                         P=np.log(d[f"{C_}|blend_aligned_level"].to_numpy().reshape(n, 13)), clean=~bad[o + 1:o + 14], kind=kind[o + 1:o + 14]))
    def pred(r, k, m=0.5):
        k = np.asarray(k).reshape(-1, 1) if np.ndim(k) else k
        return np.exp(r["P"].mean(1, keepdims=True) + k * (r["S"] - r["S"].mean(1, keepdims=True)) + m * (r["R"] - r["R"].mean(1, keepdims=True)))
    B = {}
    for kk in (0.0, 0.3, 0.5, 0.7, 1.0):
        num = {}; den = {}
        for r in recs:
            p = pred(r, kk)
            for typ in set(r["kind"]):
                c = r["clean"] & (r["kind"] == typ)
                num[typ] = num.get(typ, 0) + np.abs(r["Y"][:, c] - p[:, c]).sum(); den[typ] = den.get(typ, 0) + r["Y"][:, c].sum()
        B[kk] = {t: round(100 * num[t] / den[t], 2) for t in num}
    res["B_wape_by_k_and_week_type"] = B
    # C: 동별 k (앞쪽 시점에서 추정, EB로 전체 쪽으로 당김)
    early = [r for r in recs if r["end"] < CUT]; late = [r for r in recs if r["end"] >= CUT]
    xs, ys = {}, {}
    for r in early:
        c = r["clean"]
        y = np.log(r["Y"][:, c]); y = y - y.mean(1, keepdims=True)
        s = r["S"][:, c] - r["S"][:, c].mean(1, keepdims=True)
        rr = r["R"][:, c] - r["R"][:, c].mean(1, keepdims=True)
        for i, u in enumerate(r["units"]):
            xs.setdefault(u, []).append(s[i]); ys.setdefault(u, []).append(y[i] - 0.5 * rr[i])
    glob_x = np.concatenate([np.concatenate(v) for v in xs.values()]); glob_y = np.concatenate([np.concatenate(ys[u]) for u in xs])
    kg = float((glob_x * glob_y).sum() / (glob_x ** 2).sum())
    resid_var = float(np.var(glob_y - kg * glob_x))
    est, prec = {}, {}
    for u in xs:
        x = np.concatenate(xs[u]); y = np.concatenate(ys[u])
        sxx = (x ** 2).sum()
        est[u] = (x * y).sum() / sxx if sxx > 0 else kg; prec[u] = sxx / resid_var
    ku = np.array(list(est.values())); pu = np.array(list(prec.values()))
    tau2 = max(np.var(ku) - np.mean(1 / pu), 1e-4)
    kshr = {u: (est[u] * prec[u] + kg / tau2) / (prec[u] + 1 / tau2) for u in est}
    def wape(rs, kfun):
        a = b = 0
        for r in rs:
            p = pred(r, kfun(r)); c = r["clean"]
            a += np.abs(r["Y"][:, c] - p[:, c]).sum(); b += r["Y"][:, c].sum()
        return round(100 * a / b, 3)
    per = lambda r: np.array([kshr.get(u, kg) for u in r["units"]])
    res["C_dong_specific_k"] = {"global_k_from_early": round(kg, 3), "tau(sd of true k across dongs)": round(float(np.sqrt(tau2)), 3),
                                "shrunk_k_quantiles_10_50_90": [round(float(q), 3) for q in np.quantile(list(kshr.values()), [0.1, 0.5, 0.9])],
                                "late_origins": len(late),
                                "late_WAPE": {"champion(k=0.5)": wape(late, lambda r: 0.5), "global_k": wape(late, lambda r: kg),
                                              "dong_k(EB)": wape(late, per)}}
    lo = {}
    for r in late:
        a1 = wape([r], lambda q: 0.5); a2 = wape([r], per)
        lo[str(W[r["o"]].date())] = (a1, a2)
    res["C_dong_k_better_worse_origins"] = [sum(b < a - 1e-9 for a, b in lo.values()), sum(b > a + 1e-9 for a, b in lo.values())]
    # ---------- D ----------
    pk = []
    for t in range(4, M.n - 4):
        if bad[t] or kind[t] == "명절":
            continue
        nb = [j for j in list(range(t - 4, t)) + list(range(t + 1, t + 5)) if not bad[j]]
        if len(nb) < 6:
            continue
        base = np.nanmedian(L[nb], 0)
        z = L[t] - base
        for j in np.where(keep & (z > np.log(1.25)))[0]:
            p = widx.get(W[t] + pd.Timedelta(weeks=52))
            rep = None
            if p is not None and p + 4 < M.n and not bad[p]:
                nb2 = [q for q in list(range(p - 4, p)) + list(range(p + 1, p + 5)) if not bad[q]]
                if len(nb2) >= 6:
                    rep = bool(L[p, j] - np.nanmedian(L[nb2, j]) > np.log(1.15))
            pk.append({"week": W[t].date(), "unit": M.dongs[j], "jump_%": round(100 * (np.exp(z[j]) - 1), 1), "kind": kind[t], "repeated_next_year": rep})
    pk = pd.DataFrame(pk)
    names = pd.read_csv("build/search_v2/out/01_행정동_목록.csv", encoding="utf-8-sig", dtype={"dong_code8": str}).set_index("dong_code8").dong_name
    pk["dong"] = pk.unit.map(names)
    pk.sort_values("jump_%", ascending=False).to_csv("data/processed/diagnose_peaks.csv", index=False, encoding="utf-8-sig")
    tot_cells = int(keep.sum() * (~bad).sum())
    # 챔피언 오차 중 튄 주 몫, 작년 튄 주를 복사한 오차
    pkset = {(pd.Timestamp(w), u) for w, u in zip(pk.week, pk.unit)}
    copyset = {(pd.Timestamp(w) + pd.Timedelta(weeks=52), u) for w, u, r in zip(pk.week, pk.unit, pk.repeated_next_year) if r is False}
    e_all = e_pk = e_copy = 0; over_copy = []
    for r in recs:
        p = np.exp(r["P"])
        for h in range(13):
            if not r["clean"][h]:
                continue
            w = W[r["o"] + 1 + h]
            ae = np.abs(r["Y"][:, h] - p[:, h]); e_all += ae.sum()
            for i, u in enumerate(r["units"]):
                if (w, u) in pkset:
                    e_pk += ae[i]
                if (w, u) in copyset:
                    e_copy += ae[i]; over_copy.append(p[i, h] / r["Y"][i, h] - 1)
    res["D_peaks"] = {"peaks(>=+25%, 명절 제외)": len(pk), "share_of_dong_weeks_%": round(100 * len(pk) / tot_cells, 2),
                      "by_week_type": pk.kind.value_counts().to_dict(),
                      "repeated_next_year(+15%)": pk.repeated_next_year.value_counts(dropna=True).to_dict(),
                      "share_of_champion_abs_error_in_peak_weeks_%": round(100 * e_pk / e_all, 2),
                      "share_of_error_at_copied_one_off_peaks_%": round(100 * e_copy / e_all, 2),
                      "median_overforecast_at_copied_one_off_peaks_%": round(100 * float(np.median(over_copy)), 1) if over_copy else None,
                      "copied_cases": len(over_copy)}
    json.dump(res, open("data/processed/diagnose_lastyear.json", "w"), ensure_ascii=False, indent=1, default=str)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    print(pk.sort_values("jump_%", ascending=False).head(25).to_string(index=False))


if __name__ == "__main__":
    main()
