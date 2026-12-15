"""보조 지표 (부록용, 판정에는 쓰지 않음). 재민 scoring.Scorer 위에 붙인다.

팀이 12/6~12/8에 합의한 보조 지표 목록(config/common_scoring.yaml 밖의 것)을 한 곳에 모았다. 동 집합, 공개 시차,
마스킹, 집계 이동·원천 변경 제외는 Scorer와 똑같이 쓴다(S.excl, S.builtin_level, M.scored_weeks).

    from src.common_score.scoring import Scorer
    from src.common_score.extra_metrics import extra_level, extra_emerging
    S = Scorer(jc, peaks, source)
    lv = extra_level(S, {"ridge v2_final": R}, "fill_lastyear", events="data/processed/events/event_weeks_known.csv.gz")
    em = extra_emerging(S, {"ridge v2_final": R}, "fill_lastyear")

수준 쪽 (extra_level): 시점 × 후보 한 줄. baseline_v2, gate x=0.40, 작년 같은 주(last_year), 지속(persistence = 공개된
마지막 13주 평균을 그대로)도 후보로 같이 넣는다.
  hot_hit            현재 핫스팟 적중률: 예측 13주 평균 상위 10% 중 실제 상위 10% 비율 (README 현재 핫스팟 정의)
  hot_hit 기준선      persistence 행의 hot_hit (지난 13주 상위 10%를 그대로 쓰면 얼마나 맞나)
  entry_hit          새로 들어온 동 적중률: 실제 상위 10%인데 지속 상위 10%에는 없던 동 중 예측이 잡은 비율
  exit_hit           빠진 동 적중률: 지속 상위 10%였다가 실제로 빠진 동 중 예측도 뺀 비율
  n_entry, n_exit    분모 (0이면 NaN). n_entry_boundary: 새로 들어온 동 중 실제 순위가 경계 ±3 안인 수 (운에 가까운 경우)
  rel_mae            동마다 MAE(후보) / MAE(작년 같은 주), 동별 중앙값. 1보다 작으면 작년 같은 주보다 나음 (MASE에서 이름만 바꿈)
  shape_corr         굴곡 상관: 동마다 13주 평균을 뺀 실제와 예측의 상관, 동별 중앙값 (채점 주 7주 이상, 출렁임 있는 동만)
  amp_ratio          출렁임 비율: 예측 표준편차 / 실제 표준편차, 동별 중앙값. amp_abslog: |log 비율|의 중앙값
  sched_err          예정된 굴곡 오차: 명절·공휴일 주(kr_calendar.HOLIDAYS)와 예측 시점에 발표된 행사 주(ev_mult >= 0.05)의
                     칸에서 |log(P_w / P평균) - log(Y_w / Y평균)| 평균. sched_err_hol, sched_err_ev는 나눠 본 값.
                     persistence 행은 굴곡을 하나도 안 그리는 모델이라 "행사 무시" 기준선이 된다.
떠오름 쪽 (extra_emerging): 깨끗한 정답 집합에서
  P@5n / P@10n / P@20n  예측 1~K위 중 실제 1~K위 안에 든 비율 (개수 기준, 엄격)
  top10_in_true10pct    예측 1~10위 중 실제 상위 10% 안에 든 개수 (0~10). 발표의 "예측 상위 10개 중 몇 개 적중"이 이것이다(재민 12/15)
  팀 P@10(예측 상위 10% 중 실제 상위 10% 비율)과는 셋 다 다르다.
"""
from datetime import timedelta

import numpy as np
import pandas as pd

H = 13


def _holiday_weeks():
    from heat_ml.kr_calendar import HOLIDAYS
    return {pd.Timestamp(d) + timedelta(days=(6 - pd.Timestamp(d).weekday())) for d in HOLIDAYS}


def _event_cells(path, ev_min):
    """{origin week end: {(unit, week end)}} for announced events with weekly effect >= ev_min."""
    if path is None:
        return {}
    e = pd.read_csv(path, dtype={"unit": str}, encoding="utf-8-sig")
    e = e[e.ev_mult >= ev_min]
    out = {}
    for o, u, w in zip(pd.to_datetime(e.origin), e.unit, pd.to_datetime(e.week_end)):
        out.setdefault(o, set()).add((u, w))
    return out


def _top(v, idx, q=0.10):
    """positions (into the full dong array) of the top q of v over idx."""
    k = int(round(len(idx) * q))
    return set(idx[np.argsort(-v[idx], kind="stable")[:k]])


def _rank(v, idx):
    r = np.full(len(v), np.nan)
    r[idx[np.argsort(-v[idx], kind="stable")]] = np.arange(1, len(idx) + 1)
    return r


def extra_level(S, cands, mode, events=None, ev_min=0.05, boundary=3, builtin=True):
    M, rows = S.M, []
    hol = _holiday_weeks()
    EV = _event_cells(events, ev_min)
    for o, d in S.builtin_level(mode).items():
        origin = S.weeks[o]
        t = np.arange(o + 1, o + H + 1)
        sc = [int(x) for x in t if not M.mask[x]]
        base, _, _ = S.excl(o, sc)
        keep = ~np.isin(S.dongs, list(base))
        idx = np.flatnonzero(keep)
        sel = (~M.mask[t])[:, None] & np.isfinite(d["baseline_v2"])
        Y = np.where(sel, M.W[t], np.nan)
        X, e = S.LH.at(o, mode)
        last13 = np.nanmean(X[e - 12:e + 1], axis=0)
        LY = M.C[[S._ref(int(x)) for x in t]]
        cs = {}
        if builtin:
            cs = {"baseline_v2": d["baseline_v2"], "gate x=0.40": d["gate"]}
        cs["last_year"] = LY
        cs["persistence"] = np.tile(last13, (H, 1))
        for k, c in cands.items():
            v = S._get(c, o)
            if v is not None:
                cs[k] = v
        ybar = np.nanmean(Y, 0)
        tt, prev = _top(ybar, idx), _top(last13, idx)
        rk = _rank(ybar, idx)
        cut = int(round(len(idx) * 0.10))
        ent, ext = tt - prev, prev - tt
        n_bd = sum(abs(rk[j] - cut) <= boundary for j in ent)
        mae_ly = np.nanmean(np.abs(Y - np.where(sel, LY, np.nan)), 0)
        # 예정된 굴곡 칸: (주 번호 k, 동 위치 j)
        wk = [S.weeks[x] for x in t]
        hol_k = [k for k, w in enumerate(wk) if w in hol and sel[k].any()]
        ev = EV.get(origin, set())
        pos = {u: j for j, u in enumerate(S.dongs)}
        ev_cells = [(k, pos[u]) for (u, w) in ev if u in pos and keep[pos[u]]
                    for k in [wk.index(w)] if w in wk and sel[k, pos[u]]]
        for name, P in cs.items():
            P = np.where(sel, P, np.nan)
            pbar = np.nanmean(P, 0)
            pt = _top(pbar, idx)
            r = {"mode": mode, "origin": origin, "candidate": name, "n_dongs": len(idx),
                 "hot_hit": len(pt & tt) / len(tt),
                 "entry_hit": len(pt & ent) / len(ent) if ent else np.nan,
                 "exit_hit": len(ext - pt) / len(ext) if ext else np.nan,
                 "n_entry": len(ent), "n_exit": len(ext), "n_entry_boundary": int(n_bd)}
            mae = np.nanmean(np.abs(Y - P), 0)
            ok = keep & (mae_ly > 0)
            r["rel_mae"] = float(np.median(mae[ok] / mae_ly[ok]))
            nv = (~np.isnan(Y) & ~np.isnan(P)).sum(0)
            yc, pc = Y - ybar, P - pbar
            sy, sp = np.sqrt(np.nanmean(yc ** 2, 0)), np.sqrt(np.nanmean(pc ** 2, 0))
            sp = np.where(sp > 1e-6 * np.abs(pbar), sp, 0.0)          # 굴곡을 안 그린 예측(지속)은 0
            ok = keep & (nv >= 7) & (sy > 0) & (sp > 0)
            corr = np.nanmean(yc * pc, 0)[ok] / (sy[ok] * sp[ok])
            r["shape_corr"] = float(np.median(corr)) if ok.any() else np.nan
            ok = keep & (nv >= 7) & (sy > 0)
            amp = sp[ok] / sy[ok]
            r["amp_ratio"] = float(np.median(amp))
            r["amp_abslog"] = float(np.median(np.abs(np.log(amp[amp > 0])))) if (amp > 0).any() else np.nan   # 굴곡 없는 예측은 NaN
            ly_, ly_p = np.log(Y / ybar), np.log(P / pbar)
            err = np.abs(ly_p - ly_)
            h = [err[k, j] for k in hol_k for j in idx]
            v = [err[k, j] for k, j in ev_cells]
            hv = [x for x in h + v if np.isfinite(x)]
            r["sched_err"] = float(np.mean(hv)) if hv else np.nan
            r["sched_err_hol"] = float(np.nanmean(h)) if h else np.nan
            r["sched_err_ev"] = float(np.nanmean(v)) if v else np.nan
            r["n_sched_cells"] = len(hv)
            rows.append(r)
    return pd.DataFrame(rows)


def extra_emerging(S, cands, mode, ks=(5, 10, 20), blend=True):
    M, rows = S.M, []
    for o in M.origins(H):
        origin = S.weeks[o]
        g, _ = M.truth(o, H)
        sc = M.scored_weeks(o, H)
        preds = {}
        if blend:
            X, e = S.LH.at(o, mode)
            preds["blend"] = S.SL.blend_at(M, X, e, o)
        for k, c in cands.items():
            v = S._get(c, o)
            if v is not None:
                preds[k] = M.predicted_change(o, H, v)
        base, _, _ = S.excl(o, sc)
        km = ~np.isin(M.kdongs, list(base))
        gi = g[km]
        for name, p in preds.items():
            pi = p[km]
            r = {"mode": mode, "origin": origin, "candidate": name, "n_clean": int(km.sum())}
            for K in ks:
                tt = set(np.argsort(-gi, kind="stable")[:K])
                pp = set(np.argsort(-pi, kind="stable")[:K])
                r[f"P@{K}n"] = len(tt & pp) / K
            t10 = S.topk(gi)                                      # 실제 상위 10% (팀 정의와 같은 반올림)
            r["top10_in_true10pct"] = len(set(np.argsort(-pi, kind="stable")[:10]) & t10)
            rows.append(r)
    return pd.DataFrame(rows)


def summary(lv=None, em=None):
    """시점 평균 표 (후보별)."""
    out = {}
    if lv is not None:
        c = ["hot_hit", "entry_hit", "exit_hit", "rel_mae", "shape_corr", "amp_ratio", "amp_abslog", "sched_err", "sched_err_hol", "sched_err_ev"]
        out["level"] = lv.groupby(["mode", "candidate"])[c].mean().round(4)
        out["level_counts"] = lv.groupby(["mode", "candidate"])[["n_entry", "n_exit", "n_entry_boundary", "n_sched_cells"]].sum()
    if em is not None:
        out["emerging"] = em.groupby(["mode", "candidate"])[[x for x in em.columns if x.startswith("P@") or x == "top10_in_true10pct"]].mean().round(4)
    return out
