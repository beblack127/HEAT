"""최종 화면용 예측 자료: data/processed/site/final_site.json.gz

최종 모델(2026 시험 판정): 떠오름 ridge v2_final, 수준 v2_ly + 게이트(x = 0.40). 예측 파일은 준혁 final-test-2026
`data/processed/site/final_forecasts/` (92dea5f), 실측은 같은 커밋의 `weekly_truth.csv.gz`(2023-01 ~ 2026-11-29).

계산은 재민 Scorer(src/common_score/scoring.py)의 Masked 패널을 그대로 쓴다. 그래서 동 집합(규모 하위 25% 제외), 마스킹,
깨끗한 정답 집합(집계 이동·원천 변경 제외), 떠오름 점수(서울 안 비중의 1년 전 대비 log 변화, 원값 기준)가 팀 채점과 같다.
확인: 2026 시험 떠오름 19시점 P@10 0.62594, Spearman 0.70315, 수준 e13 0.0858 (준혁 summary.json과 같음).

탭
- 2026 실제와 비교: 시험 30시점 모두(2026-01-04 ~ 07-26, 매주). 화면 시간 막대로 넘긴다. 1·2월 말은 1년 전 비교 주(2025-01, 03~04)가 이상 구간이라
  떠오름 점수와 정답이 없다(채점 주 7주 미만). 수준만 비교한다
- 다음 13주 예측: 2026-11-29 시점(11월 끝까지 공개된 실측, 시차 없음), 2026-11-30 ~ 2027-02-28

80% 범위 (재민 C안, src/site_prep/run_uncertainty.py): 오차 e = log(실제 원값 / 예측), 동별 폭
s_j² = (n_j v_j + 52 v_all) / (n_j + 52), 예측 거리 h마다 e / s_j의 10%·90% 분위수 q, 범위 = 예측 × exp(s_j q).
뜰 가능성: ridge 순위 묶음(1~10, 11~20, 21~32, 33~48, 49~80, 81~)별로 과거 시점에서 실제 상위 10%에 든 비율.
둘 다 그 시점에 13주 정답이 이미 공개된 과거 시점만 쓴다(2026 탭은 공개 시차 a(o) 기준, 다음 13주는 11-29까지 전부).
과거 시점: 2025 설명용(ridge 51 / 수준 40) + 2026 시험(각 30).

수준 모델에 없는 2동(신설·용두 11230536, 11680675)은 ridge 예측으로 그리고 표시한다(lvsrc = "ridge").

  HEAT_S4_TARGET=<target csv from weekly_truth> HEAT_DATA_END=2026-11-29 python src/site/make_final_site_data.py \
      --jc <final-test-2026 checkout> --ff <dir with data/processed/site/final_forecasts> --peaks reports/events_jh/B_peaks_explained.csv \
      --steps <steps.csv>
HEAT_S4_TARGET 표는 weekly_truth에서 만든다: n_days = 7, seoul_y / seoul_y_raw = 426동 합 (채점에는 안 쓰임).
"""
import argparse, gzip, json, os, sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
H = 13
TEST_TABS = None   # 2026 시험 30시점 모두 (2026-01-04 ~ 07-26, 매주). 아래에서 예측 파일 이름으로 채운다
LIVE = "2026-11-29"
BINS = [10, 20, 32, 48, 80]
NONLEVEL = ("11230536", "11680675")

ap = argparse.ArgumentParser()
ap.add_argument("--jc", required=True)
ap.add_argument("--ff", required=True)
ap.add_argument("--peaks", default=str(ROOT / "reports/events_jh/B_peaks_explained.csv"))
ap.add_argument("--source", default=None)
ap.add_argument("--steps", required=True)
ap.add_argument("--out", default=str(ROOT / "data/processed/site/final_site.json.gz"))
A = ap.parse_args()
FF = Path(A.ff) / "data/processed/site/final_forecasts"
TRUTH = Path(A.ff) / "data/processed/site/weekly_truth.csv.gz"
assert os.environ.get("HEAT_DATA_END") == LIVE, "set HEAT_DATA_END=2026-11-29 and HEAT_S4_TARGET"
sys.path.insert(0, A.jc)
from src.common_score.scoring import Scorer   # noqa: E402

S = Scorer(A.jc, A.peaks, A.source or str(Path(A.jc) / "data/processed/diagnose_source_change.json"), steps=A.steps)
M, W, C, dongs, weeks = S.M, S.M.W, S.M.C, list(S.dongs), S.weeks
n = len(weeks)
o_live = n - 1
assert weeks[o_live] == pd.Timestamp(LIVE)
widx = {w: i for i, w in enumerate(weeks)}
pos = {d: j for j, d in enumerate(dongs)}
kd = list(M.kdongs)


def mon(w):
    return (pd.Timestamp(w) - timedelta(days=6)).strftime("%Y-%m-%d")


def load_frame(path):
    d = pd.read_csv(path, dtype={"unit": str}, parse_dates=["week_end"])
    return d.pivot(index="week_end", columns="unit", values="pred")


def mats(folder):
    """{origin index: (13 x len(dongs)) or None-filled} from per-origin files."""
    out = {}
    for f in sorted(Path(folder).glob("*.csv.gz")):
        o = pd.Timestamp(f.name.split("_")[-1][:10])
        P = load_frame(f)
        tw = [o + timedelta(days=7 * k) for k in range(1, H + 1)]
        X = np.full((H, len(dongs)), np.nan)
        for j, d in enumerate(dongs):
            if d in P.columns:
                X[:, j] = P[d].reindex(tw).to_numpy(dtype=float)
        out[widx.get(o, o)] = (X, P)
    return out


RID = {**mats(FF / "rehearsal2025/ridge"), **mats(FF / "test2026/ridge")}
TEST_TABS = sorted(f.name.split("_")[-1][:10] for f in (FF / "test2026/ridge").glob("*.csv.gz"))
assert len(TEST_TABS) == 30, TEST_TABS
LEV = {**mats(FF / "rehearsal2025/v2_ly_gate"), **mats(FF / "test2026/v2_ly_gate")}
NEXT_R = mats(FF / "next13")   # both files keyed by the same origin; split by name below
nr = {f.name: load_frame(f) for f in (FF / "next13").glob("*.csv.gz")}
live_tw = [weeks[o_live] + timedelta(days=7 * k) for k in range(1, H + 1)]
assert not any(k in RID for k in [o_live])


def live_mat(prefix):
    P = nr[f"{prefix}_{LIVE}.csv.gz"]
    X = np.full((H, len(dongs)), np.nan)
    for j, d in enumerate(dongs):
        if d in P.columns:
            X[:, j] = P[d].reindex(live_tw).to_numpy(dtype=float)
    return X, P


RID[o_live], LEV[o_live] = live_mat("ridge"), live_mat("v2_ly_gate")


def masked(t):
    return t < n and bool(M.mask[t])


def em_score(o, P):
    """팀 predicted_change와 같은 식을 미래 주까지: 채점 주(올해 주와 1년 전 주 모두 마스킹 아님)에서
    log(예측 서울 안 비중) - log(1년 전 원값 서울 안 비중), 규모 하위 25% 제외 동."""
    Sw = [t for t in range(o + 1, o + H + 1) if not masked(t) and not masked(t - 52)]
    if len(Sw) < 7:
        return None
    s = P[[t - o - 1 for t in Sw]].sum(0)            # 서울 안 비중은 424동 전체로 (팀 식과 같음), 그다음 규모 동만
    return (np.log(s / s.sum()) - M.lsh(W, [t - 52 for t in Sw]))[M.keep]


def clean_mask(o):
    rows = [t for t in range(o + 1, min(n, o + H + 1)) if not M.mask[t]]
    base, _, _ = S.excl(o, rows)
    return ~np.isin(M.kdongs, list(base))


def known_until(o):
    return o if o == o_live else int(weeks.get_loc(S._lkw(weeks[o])))


# ---- 과거 시점의 떠오름 적중 (순위 묶음) ----
EM_PAST = []      # (origin index, bin index per clean dong, hit per clean dong)
for p in M.origins(H):
    if p not in RID:
        continue
    g, _ = M.truth(p, H)
    sc = em_score(p, RID[p][0])
    if g is None or sc is None:
        continue
    km = clean_mask(p)
    tt = S.topk(g[km])
    order = np.argsort(-sc[km], kind="stable")
    rank = np.empty(km.sum(), int); rank[order] = np.arange(1, km.sum() + 1)
    EM_PAST.append((p, np.searchsorted(BINS, rank, side="left"), np.array([i in tt for i in range(km.sum())])))


def prob_table(o):
    a = known_until(o)
    use = [(b, h) for p, b, h in EM_PAST if p + H <= a]
    if not use:
        return None, 0
    B = np.concatenate([b for b, _ in use]); Hh = np.concatenate([h for _, h in use])
    return [float(Hh[B == k].mean()) if (B == k).any() else None for k in range(len(BINS) + 1)], len(use)


# ---- 과거 시점의 수준 오차 (C안) ----
LV_ERR = {}       # origin index -> (13 x dongs) log(actual raw / pred), NaN where masked / missing
for p, (X, _) in LEV.items():
    if not isinstance(p, (int, np.integer)) or p + H >= n:
        continue
    t = np.arange(p + 1, p + H + 1)
    Y = W[t]
    E = np.log(Y / X)
    E[M.mask[t]] = np.nan
    LV_ERR[p] = E


def band_params(o):
    a = known_until(o)
    Es = [E for p, E in LV_ERR.items() if p + H <= a]
    E = np.stack(Es)                                   # origins x 13 x dongs
    v_j = np.nanmean(E ** 2, axis=(0, 1)); n_j = np.isfinite(E).sum(axis=(0, 1))
    v_all = np.nanmean(E ** 2)
    s = np.sqrt((n_j * np.nan_to_num(v_j) + 52 * v_all) / (n_j + 52))
    Z = E / s
    q = np.array([np.nanquantile(Z[:, h, :], [0.10, 0.90]) for h in range(H)])
    past_abs = np.nanmean(np.abs(E), axis=(0, 1))
    return s, q, past_abs, len(Es)


# ---- 탭 만들기 ----
truth = pd.read_csv(TRUTH, dtype={"unit": str}, parse_dates=["week_end"])
Yfull = truth.pivot(index="week_end", columns="unit", values="y")
Rfull = truth.pivot(index="week_end", columns="unit", values="y_raw")
units = list(Yfull.columns)
hist_ax = [mon(w) for w in Yfull.index]
tabs, report = {}, {}
for key in TEST_TABS + [LIVE]:
    o = widx[pd.Timestamp(key)]
    live = o == o_live
    RX, RP = RID[o]
    LX, LP = LEV[o]
    tw = [weeks[o] + timedelta(days=7 * k) for k in range(1, H + 1)]
    # 수준 예측: v2_ly+게이트, 없으면 ridge
    F = {}
    for d in units:
        if d in LP.columns and LP[d].reindex(tw).notna().all():
            F[d] = (LP[d].reindex(tw).to_numpy(float), "level")
        elif d in RP.columns:
            F[d] = (RP[d].reindex(tw).to_numpy(float), "ridge")
    s, q, past_abs, n_lv = band_params(o)
    warn_cut = np.nanquantile(past_abs, 0.85)
    m13 = {d: float(np.mean(v[0])) for d, v in F.items()}
    lr = {d: k + 1 for k, d in enumerate(sorted(m13, key=lambda d: -m13[d]))}
    hot_n = int(round(len(lr) * 0.10))
    # 떠오름
    sc = em_score(o, RX)
    km = clean_mask(o)
    cl = [kd[i] for i in np.flatnonzero(km)] if sc is not None else []
    scc = sc[km] if sc is not None else np.array([])
    order = np.argsort(-scc, kind="stable")
    er = {cl[i]: k + 1 for k, i in enumerate(order)}
    es = {cl[i]: float(scc[i]) for i in range(len(cl))}
    prob, n_em = prob_table(o)
    em_n = int(round(len(cl) * 0.10))
    true_em = None
    if not live:
        g, _ = M.truth(o, H)
        if g is not None and cl:
            gc = g[km]; tt = S.topk(gc)
            ordg = np.argsort(-gc, kind="stable"); true_rank = {cl[i]: k + 1 for k, i in enumerate(ordg)}
            true_em = {cl[i]: (true_rank[cl[i]], i in tt) for i in range(len(cl))}
    # 실제 (2026 탭)
    act, ar = {}, {}
    if not live:
        Ya = Rfull.reindex(tw)
        am = {d: float(Ya[d].mean()) for d in F if d in Ya.columns and Ya[d].notna().all()}
        ar = {d: k + 1 for k, d in enumerate(sorted(am, key=lambda d: -am[d]))}
        act = {d: Ya[d].to_numpy(float) for d in am}
    a = known_until(o)
    Yk = Yfull.loc[:weeks[a]]
    ly_w = [w - timedelta(days=364) for w in tw]
    D, cover = {}, []
    for d, (f, src) in F.items():
        j = pos.get(d)
        sj = s[j] if j is not None else float(np.sqrt(np.nanmean(s ** 2)))
        lo, hi = f * np.exp(sj * q[:, 0]), f * np.exp(sj * q[:, 1])
        rec = {"f": [round(x) for x in f], "lo": [round(x) for x in lo], "hi": [round(x) for x in hi], "sj": float(f"{sj:.6g}"),
               "rec13": round(float(Yk[d].iloc[-13:].mean())), "ly13": round(float(Yfull[d].reindex(ly_w).mean())),
               "lr": lr[d], "warn": bool(j is not None and past_abs[j] >= warn_cut)}
        if src == "ridge":
            rec["lvsrc"] = "ridge"
        if d in er:
            b = int(np.searchsorted(BINS, er[d], side="left"))
            rec.update(er=er[d], eof=len(cl), es=round(es[d], 4), ep=None if prob is None else round(prob[b], 3))
            if true_em and d in true_em:
                rec["ea"] = [int(true_em[d][0]), bool(true_em[d][1])]
        else:
            rec["eskip"] = "small" if d not in kd else ("data" if cl else "nodata")
        if d in act:
            rec["a"] = [round(x) for x in act[d]]; rec["ar"] = ar[d]
            cover.append(((act[d] >= lo) & (act[d] <= hi)))
        D[d] = rec
    cov = float(np.concatenate(cover).mean()) if cover else None
    tabs[key] = {"origin": mon(weeks[o]), "osun": key, "oi": hist_ax.index(mon(weeks[o])), "fw": [mon(w) for w in tw],
                 "has_actual": not live, "hot_n": hot_n, "em_n": em_n, "prob": prob, "q": [[float(f"{v:.6g}") for v in row] for row in q], "coverage80": cov,
                 "known_until": mon(weeks[a]), "em_none": not cl, "dongs": D}
    report[key] = {"level_dongs": len(F), "from_ridge": sum(v[1] == "ridge" for v in F.values()), "em_clean": len(cl),
                   "band_past_origins": n_lv, "prob_past_origins": n_em, "coverage80": cov,
                   "hot_hit": (sum(1 for d in lr if lr[d] <= hot_n and ar.get(d, 1e9) <= hot_n) / hot_n) if ar else None,
                   "em_P@10": (sum(1 for d in er if er[d] <= em_n and true_em and true_em.get(d, (0, False))[1]) / em_n) if true_em else None,
                   "top10_in_true10pct": (sum(1 for d in er if er[d] <= 10 and true_em and true_em.get(d, (0, False))[1])) if true_em else None}

hist = {"ax": hist_ax, "y": {d: [None if not np.isfinite(v) else round(float(v)) for v in Yfull[d].to_numpy()] for d in units}}
out = {"made": "src/site/make_final_site_data.py", "forecasts": "final-test-2026 92dea5f", "tabs": tabs, "hist": hist,
       "fix": [["2024-08-01", "2024-10-31"], ["2025-01-01", "2025-01-31"], ["2025-03-01", "2025-04-30"]], "report": report}
Path(A.out).parent.mkdir(parents=True, exist_ok=True)
with gzip.open(A.out, "wt", encoding="utf-8") as fh:
    json.dump(out, fh, ensure_ascii=False, separators=(",", ":"))
print(json.dumps(report, ensure_ascii=False, indent=1))

# ---- 확인: 2026 시험 30시점 전체의 80% 범위 포함률 (각 시점에서 알 수 있던 오차만으로 만든 범위) ----
cov_all = []
for key in sorted(k for k in LEV if isinstance(k, (int, np.integer)) and weeks[k] >= pd.Timestamp("2026-01-01") and k != o_live):
    s_, q_, _, _ = band_params(key)
    X = LEV[key][0]; t = np.arange(key + 1, key + H + 1); Y = W[t]
    lo, hi = X * np.exp(s_ * q_[:, [0]]), X * np.exp(s_ * q_[:, [1]])
    ok = np.isfinite(X) & np.isfinite(Y)
    cov_all.append(((Y >= lo) & (Y <= hi))[ok].mean())
print("coverage80 over 2026 test origins:", round(float(np.mean(cov_all)), 3), "min", round(float(np.min(cov_all)), 3), "max", round(float(np.max(cov_all)), 3), "n", len(cov_all))
