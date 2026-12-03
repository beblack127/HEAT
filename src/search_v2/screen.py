"""사전 점검 + 학습 없는 확인 + 시차 상관 (config/search_plan.yaml). 판정에는 쓰지 않는다(보고용).

1. 사전 점검: 13주 마스킹 34개 시점, 규모 하한 318개 동(집계 이동 동 제외).
   정답 떠오름 g에서 최근 4주 변화·모멘텀으로 설명되는 부분을 뺀 잔차와 각 검색 피처의 순위 상관(시점 평균). 재민 기준 0.1
2. blend + β × z(s_gap): β는 목표가 2024-10-27 전에 끝나는 시점에서만 고르고(P@10 평균 최대, 동률이면 작은 β), 나머지 시점에서 보고
3. 시차 상관: 주 t마다 318개 동 사이 순위 상관(검색 4주 비중의 1년 전 대비 변화 at t−k ↔ 방문 같은 변화 at t), k = −8…8.
   두 쪽 모두 이상 구간·그 1년 뒤 주가 아닌 주만. 2024-01-07 ~ 2025-08-31
사용: python3 -m src.search_v2.screen V0 V2a ...
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from heat_dl.s4 import LAG, Masked, S4Panel, spearman, topk
from heat_ml.search import SEARCH_COLUMNS, load_share, search_features

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "data/processed/search_v2"
CUT = pd.Timestamp("2024-10-27")
BETAS = [round(0.05 * i, 2) for i in range(11)]


def p_at(pred, truth, q=0.10):
    k = topk(truth, q)
    return len(topk(pred, q) & k) / len(k)


def resid(y, X):
    X = np.column_stack([np.ones(len(y)), X])
    m = np.isfinite(y) & np.isfinite(X).all(1)
    b, *_ = np.linalg.lstsq(X[m], y[m], rcond=None)
    r = np.full(len(y), np.nan); r[m] = y[m] - X[m] @ b
    return r


def run(version, panel, M):
    share = load_share(D / f"dong_share_{version}.csv.gz").reindex(columns=M.dongs)
    hist_all = panel.s4.loc[M.weeks, M.dongs]
    rows = []
    for o in M.origins(13):
        origin = M.weeks[o]
        truth, nw = M.truth(o, 13)
        base = M.baselines(o, 13)
        drop = M.transfer_affected(o, 13)
        ok = np.array([d not in drop for d in M.kdongs])
        feats, raw = search_features(share, hist_all.loc[:origin], origin)
        f = feats.reindex(M.kdongs)
        y = truth[ok]
        X = np.column_stack([base["change_4w(최근 4주 변화)"][ok], base["momentum(13주 변화)"][ok]])
        r = resid(y, X)
        row = {"origin": str(origin.date()), "target_end": str(M.weeks[o + 13].date()), "n_scored_weeks": nw}
        for c in SEARCH_COLUMNS:
            row[f"resid_rho_{c}"] = spearman(f[c].to_numpy()[ok], r)
            row[f"rho_{c}"] = spearman(f[c].to_numpy()[ok], y)
        blend = base["blend(4주 변화+0.25×기저 단계)"][ok]
        gap = np.nan_to_num(f["s_gap"].to_numpy()[ok])
        sd = np.nanstd(blend)
        for bta in BETAS:
            row[f"p10_beta_{bta}"] = p_at(blend + bta * sd * gap, y)
        rows.append(row)
    df = pd.DataFrame(rows)
    train = df[pd.to_datetime(df.target_end) < CUT]
    best = max(BETAS, key=lambda b: (round(train[f"p10_beta_{b}"].mean(), 6), -b))
    rest = df[pd.to_datetime(df.target_end) >= CUT]
    out = {"version": version, "origins": len(df), "beta_select_origins": len(train), "beta_report_origins": len(rest),
           "resid_rho_mean": {c: round(df[f"resid_rho_{c}"].mean(), 4) for c in SEARCH_COLUMNS},
           "rho_mean": {c: round(df[f"rho_{c}"].mean(), 4) for c in SEARCH_COLUMNS},
           "gate_0.1_passed": any(df[f"resid_rho_{c}"].mean() >= 0.1 for c in SEARCH_COLUMNS),
           "beta_chosen": best,
           "p10_blend_rest": round(rest["p10_beta_0.0"].mean(), 4),
           "p10_blend_plus_beta_rest": round(rest[f"p10_beta_{best}"].mean(), 4),
           "p10_by_beta_all": {b: round(df[f"p10_beta_{b}"].mean(), 4) for b in BETAS}}
    df.to_csv(D / f"screen_{version}_by_origin.csv", index=False)
    # 3. 시차 상관
    weeks = pd.DatetimeIndex(M.weeks)
    sw = share.reindex(weeks)
    def yoy4(wide, i):
        a = wide.iloc[i - 3:i + 1].sum(); b = wide.iloc[i - 3 - 52:i + 1 - 52].sum()
        return (np.log(a / a.sum()) - np.log(b / b.sum())).reindex(M.kdongs).to_numpy()
    clean = lambda i: all(M.ok[j] and not M.mask[j] for j in range(i - 3, i + 1))
    lead = {}
    for k in range(-8, 9):
        rs = []
        for i in range(len(weeks)):
            if weeks[i] < pd.Timestamp("2024-01-07") or i - k < 56 or i - k >= len(weeks) or not (clean(i) and clean(i - k)):
                continue
            rs.append(spearman(yoy4(sw, i - k), yoy4(hist_all, i)))
        lead[k] = round(float(np.nanmean(rs)), 4) if rs else None
    out["lead_lag_rho (k>0: search leads)"] = lead
    return out


def main():
    panel = S4Panel()
    M = Masked(panel)
    res = [run(v, panel, M) for v in sys.argv[1:]]
    json.dump(res, open(D / f"screen_{'_'.join(sys.argv[1:])}.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
