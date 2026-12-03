"""생활이동 빈 주 채우기 + 정확도 점검 (재현, 2026-12-04).

예측 시점 o에서 생활이동은 release_calendar.csv의 mobility_last_week(a)까지만 안다. a+1..o 주(빈 주, 2~6주)를 채운다.
방식 (모두 o에 알 수 있던 값만 사용):
  recent      최근 4주 평균 (a−3..a)
  lastyear    작년 같은 주 × (최근 4주 / 작년 같은 4주)          ← 경호 방식과 같은 생각
  subway      지하철 하차(w) × (최근 4주 생활이동 / 같은 4주 지하철)
  subway_yoy  lastyear × (지하철 w / 작년 지하철 w) ÷ (지하철 최근 4주 / 작년 같은 4주)   작년 모양 + 올해 지하철 편차
  avg_ly_subway  lastyear와 subway의 평균
  마지막 빈 주(o 주)는 지하철을 월~목만 알 수 있어서 월~목 평균끼리 비율을 쓴다.
  지하철이 없는 동(7개)은 lastyear, 작년 값이 없으면(2024-02 전 시점) recent로 채운다.
생활이동 값은 S4 보정 패널(Masked.C)을 쓴다(보정 계수는 전체 자료로 정해져 있음: 팀 패널 그대로).
점검: (1) 빈 주 WAPE (이상 구간 주 제외), (2) 떠오름 blend P@10: 빈 주 그대로 / 채움 / 다 안다고 가정
출력: data/interim/gapfill/gapfill.csv.gz (git 제외: 생활이동 파생값), reports/gapfill/*.json|csv
사용: PYTHONPATH=. python3 src/gapfill/fill.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from heat_dl.s4 import LAG, Masked, S4Panel, topk
from src.search_v2.lead_screen import _sp

ROOT = Path("/home/claude/heat")
METHODS = ["recent", "lastyear", "subway", "subway_yoy", "avg_ly_subway"]
H = 13
CUT = pd.Timestamp("2024-10-27")


def load_subway(M):
    s = pd.read_csv(ROOT / "data/processed/gapfill/subway_weekly.csv.gz", dtype={"unit": str}, parse_dates=["week_end"])
    idx = pd.DatetimeIndex(M.weeks)
    S7 = s.pivot(index="week_end", columns="unit", values="alight_7d").reindex(index=idx, columns=M.dongs).to_numpy(float)
    SM = s.pivot(index="week_end", columns="unit", values="alight_mt").reindex(index=idx, columns=M.dongs).to_numpy(float)
    kind = s.groupby("unit").kind.first().reindex(M.dongs).fillna("none").to_numpy()
    return S7, SM, kind


def fills(M, C, S7, SM, o, a):
    """반환: {방식: (빈 주 수 × 동) 배열}. C는 생활이동, a 이후는 쓰지 않는다."""
    rec = C[a - 3:a + 1].sum(0)
    out = {m: [] for m in METHODS}
    has_ly = a - 55 >= 0
    for w in range(a + 1, o + 1):
        S = SM if w == o else S7
        r = rec / 4
        ly = C[w - 52] * rec / C[a - 55:a - 51].sum(0) if has_ly else np.full_like(r, np.nan)
        sw = S[w] * rec / S7[a - 3:a + 1].sum(0) if w != o else S[w] * rec / SM[a - 3:a + 1].sum(0)
        if has_ly:
            Sp = SM if w == o else S7
            syo = ly * (S[w] / Sp[w - 52]) / (Sp[a - 3:a + 1].sum(0) / Sp[a - 55:a - 51].sum(0))
        else:
            syo = np.full_like(r, np.nan)
        out["recent"].append(r); out["lastyear"].append(ly); out["subway"].append(sw); out["subway_yoy"].append(syo)
        out["avg_ly_subway"].append((ly + sw) / 2)
    res = {}
    for m, v in out.items():
        v = np.array(v)
        fb = np.where(np.isfinite(np.array(out["lastyear"])), np.array(out["lastyear"]), np.array(out["recent"]))
        res[m] = np.where(np.isfinite(v) & (v > 0), v, fb)
    return res


def lsh(X, rows):
    s = np.nansum(X[rows], 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.log(s / s.sum())
    r[~np.isfinite(r)] = np.nan
    return r


def blend(X, M, info_end, o):
    r = lambda x, y: list(range(x, y + 1))
    lB = lsh(X, r(o + 1 - LAG, o + H - LAG))
    yo4 = lsh(X, r(info_end - 3, info_end)) - lsh(X, r(info_end - 3 - LAG, info_end - LAG))
    return (yo4 + 0.25 * (lsh(X, r(info_end - 3 - LAG, info_end - LAG)) - lB))[M.keep], yo4[M.keep]


def p10(p, t):
    k = topk(t)
    return len(topk(p) & k) / len(k)


def main():
    panel = S4Panel(); M = Masked(panel)
    C = M.C
    S7, SM, kind = load_subway(M)
    cal = pd.read_csv(ROOT / "data/processed/gapfill/release_calendar.csv", parse_dates=["origin", "mobility_last_week"]).set_index("origin")
    widx = {w: i for i, w in enumerate(pd.DatetimeIndex(M.weeks))}
    rows, err = [], []
    for o in range(60, M.n):
        a = widx[cal.loc[M.weeks[o], "mobility_last_week"]]
        F = fills(M, C, S7, SM, o, a)
        for m, v in F.items():
            for k, w in enumerate(range(a + 1, o + 1)):
                rows.append(pd.DataFrame({"origin": M.weeks[o], "week_end": M.weeks[w], "gap_k": o - w, "method": m,
                                          "unit": M.dongs, "filled": v[k]}))
                if not M.mask[w]:
                    ok = np.isfinite(C[w]) & np.isfinite(v[k])
                    for kd in ("own", "near1km", "none"):
                        sel = ok & (kind == kd)
                        err.append({"origin": M.weeks[o], "w": M.weeks[w], "weeks_after_known": w - a, "method": m, "kind": kd,
                                    "abs": float(np.abs(v[k][sel] - C[w][sel]).sum()), "act": float(C[w][sel].sum())})
    out = ROOT / "data/interim/gapfill"; out.mkdir(parents=True, exist_ok=True)
    pd.concat(rows).to_csv(out / "gapfill.csv.gz", index=False)
    e = pd.DataFrame(err)
    e = e[e.origin >= "2024-03-01"]
    tab = lambda g: (100 * g["abs"].sum() / g["act"].sum()).round(2)
    res = {"gap_week_wape_all": e.groupby("method").apply(tab).to_dict(),
           "by_weeks_after_known": e.groupby(["weeks_after_known", "method"]).apply(tab).unstack().round(2).to_dict(orient="index"),
           "by_subway_kind": e.groupby(["kind", "method"]).apply(tab).unstack().round(2).to_dict(orient="index")}
    # 떠오름: 빈 주 그대로 / 채움 / 다 안다고 가정
    pr = []
    for o in M.origins(H):
        a = widx[cal.loc[M.weeks[o], "mobility_last_week"]]
        y, _ = M.truth(o, H)
        km = np.array([d not in M.transfer_affected(o, H) for d in M.kdongs])
        oracle, now4 = blend(C, M, o, o)
        stale, old4 = blend(C, M, a, o)
        row = {"origin": M.weeks[o], "end": M.weeks[o + H], "gap": o - a, "oracle": p10(oracle[km], y[km]), "stale": p10(stale[km], y[km]),
               "rho4_stale": _sp(old4[km], now4[km])}
        F = fills(M, C, S7, SM, o, a)
        for m, v in F.items():
            X = C.copy(); X[a + 1:o + 1] = v
            b, f4 = blend(X, M, o, o)
            row[m] = p10(b[km], y[km]); row[f"rho4_{m}"] = _sp(f4[km], now4[km])
        pr.append(row)
    p = pd.DataFrame(pr)
    cols = ["oracle", "stale", *METHODS]
    res["blend_P@10_34_origins"] = p[cols].mean().round(4).to_dict()
    res["blend_P@10_23_later_origins"] = p[p.end >= CUT][cols].mean().round(4).to_dict()
    res["nowcast_rank_corr_current_4w"] = p[[c for c in p.columns if c.startswith("rho4_")]].mean().round(4).to_dict()
    res["vs_stale_better_equal_worse"] = {m: [int((p[m] > p.stale + 1e-9).sum()), int((abs(p[m] - p.stale) <= 1e-9).sum()), int((p[m] < p.stale - 1e-9).sum())] for m in METHODS}
    res["mean_gap_weeks"] = round(float(p.gap.mean()), 2)
    p.to_csv(ROOT / "reports/gapfill/blend_by_origin.csv", index=False)
    json.dump(res, open(ROOT / "reports/gapfill/summary.json", "w"), ensure_ascii=False, indent=1, default=str)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
