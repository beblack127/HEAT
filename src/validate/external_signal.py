"""떠오름 예측을 생활이동 밖의 신호로 대조한다 (판정에 쓰지 않는 확인용).

대상: 최종 떠오름 모델 ridge v2_final의 시점별 예측(준혁 final_forecasts: 2025 설명용 + 2026 시험).
채점과 같은 동 집합(재민 Scorer: 규모 하위 25% 제외, 깨끗한 정답 집합)과 같은 떠오름 점수를 쓴다.

신호 (예측한 13주 창과 같은 달, 생활이동과 따로 모은 자료)
- 검색: 네이버 데이터랩 동별 검색 지수의 서울 대비 비중(seoul_share). 창의 달 평균 / 1년 전 같은 달 평균, log.
  떠오름 정의(서울 안 비중의 1년 전 대비 변화)와 같은 꼴이다. 자료는 2026-10까지.
- 음식점: 인허가 개폐업. 창의 달 순개업(개업 - 폐업, 일괄 폐업 제외) / 창 직전 달 영업 점포, 서울 전체 같은 비율을 뺀다.
  영업 점포 30곳 미만 동은 뺀다(비율이 불안정). 자료는 2026-09까지.
창의 달 = 창 13주의 주 끝 날짜가 2주 이상 들어간 달. 그 달이 모두 자료에 있는 시점만 쓴다.

비교
- 고른 동(예측 상위 10%) vs 나머지 동: 신호 중앙값 차이, 시점마다 고른 동 중앙값이 더 큰 비율
- "고른 동 중 신호 상위 10%에 든 비율" (무작위로 고르면 10%). 같은 값을 실제 상위 10%(생활이동 정답)로도 낸다
- 무작위 고르기 1000번(시드 42)과 비교한 p값: 시점마다 고른 동 수만큼 무작위로 뽑아 평균을 낸다

  HEAT_S4_TARGET=/tmp/target_site.csv HEAT_DATA_END=2026-11-29 python src/validate/external_signal.py \
      --jc <final-test-2026 checkout> --ff <final_forecasts 부모> --steps <steps.csv>
"""
import argparse, os, sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
H = 13
MERGE = {"11230515": "11230536", "11230533": "11230536"}

ap = argparse.ArgumentParser()
ap.add_argument("--jc", required=True)
ap.add_argument("--ff", required=True)
ap.add_argument("--steps", required=True)
ap.add_argument("--peaks", default=str(ROOT / "reports/events_jh/B_peaks_explained.csv"))
ap.add_argument("--out", default=str(ROOT / "reports/external_signal"))
A = ap.parse_args()
assert os.environ.get("HEAT_DATA_END") == "2026-11-29"
sys.path.insert(0, A.jc)
from src.common_score.scoring import Scorer   # noqa: E402

S = Scorer(A.jc, A.peaks, str(Path(A.jc) / "data/processed/diagnose_source_change.json"), steps=A.steps)
M, W, weeks = S.M, S.M.W, S.weeks
n = len(weeks)
widx = {w: i for i, w in enumerate(weeks)}
dongs = list(S.dongs)
kd = [str(x) for x in M.kdongs]
FF = Path(A.ff) / "data/processed/site/final_forecasts"


def mats(folder, tag):
    out = {}
    for f in sorted(Path(folder).glob("*.csv.gz")):
        o = pd.Timestamp(f.name.split("_")[-1][:10])
        P = pd.read_csv(f, dtype={"unit": str}, parse_dates=["week_end"]).pivot(index="week_end", columns="unit", values="pred")
        tw = [o + timedelta(days=7 * k) for k in range(1, H + 1)]
        X = np.full((H, len(dongs)), np.nan)
        for j, d in enumerate(dongs):
            if d in P.columns:
                X[:, j] = P[d].reindex(tw).to_numpy(dtype=float)
        if o in widx:
            out[widx[o]] = (X, tag)
    return out


RID = {**mats(FF / "rehearsal2025/ridge", "2025"), **mats(FF / "test2026/ridge", "2026")}
masked = lambda t: t < n and bool(M.mask[t])


def em_score(o, P):   # make_final_site_data.em_score와 같다
    Sw = [t for t in range(o + 1, o + H + 1) if not masked(t) and not masked(t - 52)]
    if len(Sw) < 7:
        return None
    s = P[[t - o - 1 for t in Sw]].sum(0)
    return (np.log(s / s.sum()) - M.lsh(W, [t - 52 for t in Sw]))[M.keep]


def clean_mask(o):
    rows = [t for t in range(o + 1, min(n, o + H + 1)) if not M.mask[t]]
    base, _, _ = S.excl(o, rows)
    return ~np.isin(M.kdongs, list(base))


# ---- 신호 자료 ----
sr = pd.read_csv(ROOT / "data/processed/search/행정동_검색지수_월별.csv", encoding="utf-8-sig", dtype={"dong_code8": str})
sr = sr[sr.tier.eq("전체")].assign(dong=lambda d: d.dong_code8.map(lambda c: MERGE.get(c, c)))
SH = sr.groupby(["dong", "month"]).seoul_share.sum().unstack()          # dong x month
fn = pd.read_csv(ROOT / "data/processed/fnb/행정동_개폐업_월별.csv", encoding="utf-8-sig", dtype={"code": str})
seoul = fn[fn.level.eq("seoul")].set_index("month")
fd = fn[fn.level.eq("dong")].assign(dong=lambda d: d.code.map(lambda c: MERGE.get(c, c)))
fd = fd.groupby(["dong", "month"])[["개업", "폐업_일괄제외", "영업점포"]].sum()
NET = (fd["개업"] - fd["폐업_일괄제외"]).unstack()
STOCK = fd["영업점포"].unstack()
S_NET = seoul["개업"] - seoul["폐업_일괄제외"]


def win_months(o):
    ends = [weeks[o] + timedelta(days=7 * k) for k in range(1, H + 1)]
    c = pd.Series([e.strftime("%Y-%m") for e in ends]).value_counts()
    return sorted(c[c >= 2].index)


def prev_month(m):
    return (pd.Period(m, "M") - 1).strftime("%Y-%m")


def ly(m):
    return (pd.Period(m, "M") - 12).strftime("%Y-%m")


def search_sig(ms):
    if not all(m in SH.columns and ly(m) in SH.columns for m in ms):
        return None
    now, old = SH[ms].mean(1), SH[[ly(m) for m in ms]].mean(1)
    return np.log(now / old).where((now > 0) & (old > 0))


def fnb_sig(ms):
    p = prev_month(ms[0])
    if not all(m in NET.columns for m in ms) or p not in STOCK.columns:
        return None
    base = STOCK[p]
    r = NET[ms].sum(1) / base - S_NET[ms].sum() / seoul.loc[p, "영업점포"]
    return r.where(base >= 30)


# ---- 시점별 ----
rng = np.random.default_rng(42)
rows, perm = [], {}
for o in sorted(RID):
    X, tag = RID[o]
    g, _ = M.truth(o, H)
    sc = em_score(o, X)
    if g is None or sc is None:
        continue
    km = clean_mask(o)
    cl = np.array(kd)[km]
    k10 = int(round(km.sum() * 0.10))
    pred_top = set(cl[np.argsort(-sc[km], kind="stable")[:k10]])
    tt = S.topk(g[km]); true_top = set(cl[list(tt)])
    ms = win_months(o)
    for sig_name, fun in (("검색", search_sig), ("음식점", fnb_sig)):
        sig = fun(ms)
        if sig is None:
            continue
        v = sig.reindex(cl).dropna()
        if len(v) < 50:
            continue
        top_sig = set(v.sort_values(ascending=False).index[:int(round(len(v) * 0.10))])
        P_ = [c for c in v.index if c in pred_top]; T_ = [c for c in v.index if c in true_top]
        R_ = [c for c in v.index if c not in pred_top]
        rows.append({"period": tag, "origin": weeks[o].date(), "signal": sig_name, "months": f"{ms[0]}~{ms[-1]}", "n": len(v),
                     "n_pick": len(P_), "pick_med": v[P_].median(), "rest_med": v[R_].median(), "true_med": v[T_].median(),
                     "pick_in_sigtop": np.mean([c in top_sig for c in P_]), "true_in_sigtop": np.mean([c in top_sig for c in T_]),
                     "pick_pos": np.mean(v[P_] > v.median())})
        # 무작위로 같은 수를 고를 때 "신호 상위 10% 안" 비율
        perm.setdefault((tag, sig_name), []).append(
            [np.mean([c in top_sig for c in rng.choice(v.index, len(P_), replace=False)]) for _ in range(1000)])

R = pd.DataFrame(rows)
out = Path(A.out); out.mkdir(parents=True, exist_ok=True)
R.to_csv(out / "by_origin.csv", index=False, encoding="utf-8-sig")
summ = []
for (tag, sig), d in R.groupby(["period", "signal"]):
    pm = np.array(perm[(tag, sig)]).mean(0)          # 무작위 1000번 각각의 시점 평균
    obs = d.pick_in_sigtop.mean()
    summ.append({"period": tag, "signal": sig, "origins": len(d), "months": f"{d.months.iloc[0][:7]} ~ {d.months.iloc[-1][-7:]}",
                 "pick_in_sigtop": obs, "true_in_sigtop": d.true_in_sigtop.mean(), "random": pm.mean(),
                 "p_random": (np.sum(pm >= obs) + 1) / (len(pm) + 1),
                 "pick_med": d.pick_med.median(), "rest_med": d.rest_med.median(), "true_med": d.true_med.median(),
                 "share_origins_pick_gt_rest": (d.pick_med > d.rest_med).mean(), "pick_above_median": d.pick_pos.mean()})
Sm = pd.DataFrame(summ)
Sm.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(Sm.round(3).to_string(index=False))
