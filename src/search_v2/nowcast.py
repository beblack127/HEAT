"""나우캐스팅 점검: 생활이동이 실제 공개 시차만큼 늦게 알려질 때, 검색이 그 빈 주를 메워 주는가 (보고용, 사후 점검).

공개 시차 (OA-22298 파일 목록, 2026-12-03 확인): 월 파일이 다음 달 5~9일에 올라온다.
  -> 예측 시점 o(일요일)에 쓸 수 있는 방문 = 공개된 마지막 달 말일 이전에 끝난 주까지 (공개일 = 다음 달 10일로 보수적으로 둠)
  -> o 기준 1~6주 늦다(평균 약 3.5주)
검색은 o − 1주까지 (지금과 같음).

비교 (팀 blend = 최근 4주 변화 + 0.25 × 기저 단계, 정답·채점은 Masked 그대로):
  oracle    방문을 o까지 안다고 보고 만든 blend (지금 실험의 가정)
  stale     방문을 공개된 주 a까지만 써서 만든 blend
  stale+S   stale + β × z(검색 비중 변화: a까지 4주 → o−1까지 4주)   β는 목표가 2024-10-27 전에 끝나는 시점에서 고름
  stale+P   stale + β × z(방문 자체의 같은 빈 구간 변화는 모르므로) 대신 위약: 검색을 동 사이 무작위로 섞은 것
또 '지금 4주 변화'(o 기준, 실제 값)를 stale 값과 stale+검색이 얼마나 맞히는지(순위 상관)도 본다.
사용: PYTHONPATH=. python3 src/search_v2/nowcast.py V0 V4m
"""
import json
import sys

import numpy as np
import pandas as pd

from heat_dl.s4 import LAG, topk
from heat_ml.search import load_share
from src.search_v2.lead_screen import _sp, setup

H = 13
CUT = pd.Timestamp("2024-10-27")
BETAS = [round(0.1 * i, 1) for i in range(16)]
RELEASE_DAY = 10


def last_known_week(M, o):
    D = M.weeks[o]
    m = (D - pd.Timedelta(days=RELEASE_DAY - 1)).to_period("M") - 1     # 공개된 마지막 달
    end = m.to_timestamp(how="end").normalize()
    return int(np.searchsorted(M.weeks, end, side="right")) - 1           # 그 달 말일 이전 마지막 일요일


def lsh(X, rows):
    s = np.nansum(X[rows], 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.log(s / s.sum())
    r[~np.isfinite(r)] = np.nan
    return r


def blend(M, a, o):
    """정보는 a주까지, 목표 창은 o+1..o+H."""
    C, r = M.C, (lambda x, y: list(range(x, y + 1)))
    lB = lsh(C, r(o + 1 - LAG, o + H - LAG))
    yo4, ly4 = lsh(C, r(a - 3, a)) - lsh(C, r(a - 3 - LAG, a - LAG)), lsh(C, r(a - 3 - LAG, a - LAG))
    return (yo4 + 0.25 * (ly4 - lB))[M.keep], yo4[M.keep]


def z(x):
    x = np.asarray(x, float)
    return np.nan_to_num((x - np.nanmean(x)) / np.nanstd(x))


def p10(pred, truth):
    t = topk(truth)
    return len(topk(pred) & t) / len(t)


def run(version, M, placebo=False):
    S = load_share(f"data/processed/search_v2/dong_share_{version}.csv.gz",
                   42 if placebo else None, list(M.kdongs) if placebo else None)
    S = S.reindex(index=pd.DatetimeIndex(M.weeks), columns=M.dongs).to_numpy(dtype=float)
    rows = []
    for o in M.origins(H):
        y, _ = M.truth(o, H)
        a = last_known_week(M, o)
        ok = np.array([d not in M.transfer_affected(o, H) for d in M.kdongs])
        oracle, now4 = blend(M, o, o)
        stale, old4 = blend(M, a, o)
        ds = (lsh(S, list(range(o - 4, o))) - lsh(S, list(range(a - 3, a + 1))))[M.keep]   # 검색 o−4..o−1 vs a−3..a
        sd = np.nanstd(stale[ok])
        row = {"origin": M.weeks[o], "target_end": M.weeks[o + H], "visit_lag_weeks": o - a,
               "p10_oracle": p10(oracle[ok], y[ok]), "nowcast_rho_stale": _sp(old4[ok], now4[ok]),
               "nowcast_rho_stale+search": _sp((old4 + np.nanstd(old4) * 0.5 * z(ds))[ok], now4[ok]),
               "rho_dsearch_vs_true_visit_gap": _sp(ds[ok], (now4 - old4)[ok])}
        for b in BETAS:
            row[f"p10_b{b}"] = p10((stale + b * sd * z(ds))[ok], y[ok])
        rows.append(row)
    df = pd.DataFrame(rows)
    tr, te = df[df.target_end < CUT], df[df.target_end >= CUT]
    best = max(BETAS, key=lambda b: (round(tr[f"p10_b{b}"].mean(), 6), -b))
    out = {"version": version + (" placebo" if placebo else ""), "origins": len(df), "select_origins": len(tr), "report_origins": len(te),
           "visit_lag_weeks_mean": round(float(df.visit_lag_weeks.mean()), 2),
           "visit_lag_weeks_range": [int(df.visit_lag_weeks.min()), int(df.visit_lag_weeks.max())],
           "beta_chosen": best,
           "P@10_report": {"oracle": round(te.p10_oracle.mean(), 4), "stale": round(te["p10_b0.0"].mean(), 4),
                           "stale+search": round(te[f"p10_b{best}"].mean(), 4)},
           "P@10_all_by_beta": {b: round(df[f"p10_b{b}"].mean(), 4) for b in BETAS},
           "stale+search_vs_stale_report_better_equal_worse": [int((te[f"p10_b{best}"] > te["p10_b0.0"] + 1e-9).sum()),
                                                               int((abs(te[f"p10_b{best}"] - te["p10_b0.0"]) <= 1e-9).sum()),
                                                               int((te[f"p10_b{best}"] < te["p10_b0.0"] - 1e-9).sum())],
           "rho_search_change_vs_unseen_visit_change": round(df.rho_dsearch_vs_true_visit_gap.mean(), 4),
           "nowcast_rho_current_4w": {"stale": round(df.nowcast_rho_stale.mean(), 4),
                                      "stale+search(0.5sd)": round(df["nowcast_rho_stale+search"].mean(), 4)}}
    df.to_csv(f"data/processed/search_v2/nowcast_{version}{'_placebo' if placebo else ''}.csv", index=False)
    return out


def main():
    _, M = setup()
    res = [run(v, M) for v in sys.argv[1:]] + [run(sys.argv[1], M, placebo=True)]
    json.dump(res, open("data/processed/search_v2/nowcast.json", "w"), ensure_ascii=False, indent=1, default=str)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
