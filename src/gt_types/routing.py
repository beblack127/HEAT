"""실험 4 유형별 맞춤 모델: 배정 정하기(2025) → 합친 예측 → 서울 전체 채점. 2026-12-10 재현.

python -m src.gt_types.routing --jc <junhyeok-common 체크아웃(재민 src/common_score, steps.csv 포함)>

규칙 (docs/experiments/type_routing_plan.md §5, §8, §9, 가설 고정 e6c0f10)
  - 동이 30개 미만인 유형(행사장, 대학가, 업무지구, 관광·도심, 발달상권): 가설표 첫 번째 모델 그대로(결과로 고르지 않음)
  - 큰 유형(한강·공원, 신흥 변화, 주거): 2025 시점 전체로 고른다. 기본은 챔피언. 유형 안 e13(시점별 동 중앙값)에서
    합의 수준 규칙(평균 0.05%p 이상 낮음, 부트스트랩 0.90 이상, 13주 묶음 이김 ≥ 짐)을 넘는 후보만, 그중 평균이 가장 낮은 것
  - 떠오름은 유형별 주 지표가 없으므로(P@10은 서울 전체 순위) 큰 유형은 떠오름 챔피언(ridge v2_final)을 그대로 쓴다
  - 배정된 모델이 그 시점 예측이 없으면 그 영역 챔피언으로 채운다(baseline_v2는 수준 40시점만 있음)
출력
  config/type_routing_assignment.yaml   배정(2026 시험에 그대로 쓴다)
  heat_ml/types/runs/routed_{level,emerging}/s4_lag_fill_lastyear/ridge_<origin>.csv.gz   2025 합친 예측(공통 형식)
  reports/types_exp4/routing_selection.json, routing_judge.json   고르기 근거와 서울 전체 판정(2025 설명용)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
COND = "ridge|base_lag0_aligned+holiday+festival_sens+semester+semester_amp"
NAMES = {"C1": "행사장", "C2": "한강·공원", "C3": "대학가", "C4": "업무지구", "C5": "관광·도심",
         "C6": "발달상권", "C7": "신흥 변화", "C8": "주거"}
# 가설표 첫 번째 모델 (§4 + §8 대학가 수정). 결과로 고르지 않는 작은 유형
HYPOTHESIS = {"행사장": "ridge_event", "대학가": "ridge v2_final", "업무지구": "baseline_v2",
              "관광·도심": "ets_yoy", "발달상권": "ridge v2_final"}
LARGE = ("한강·공원", "신흥 변화", "주거")
CHAMP = {"level": "baseline_v2", "emerging": "ridge v2_final"}
MIN_DIFF = 0.0005


def apply_assignment(preds, champion, unit_types, assignment):
    """2026 시험용: 한 시점의 합친 예측.
    preds: {모델 이름: (13 x 동) 예측}, champion: 그 영역 챔피언 이름, unit_types: 동 순서대로 유형 이름 배열,
    assignment: config/type_routing_assignment.yaml의 assignment[영역]. 배정 모델 예측이 없으면 챔피언 값을 쓴다."""
    X = np.array(preds[champion], dtype=float, copy=True)
    for t, m in assignment.items():
        if m in preds and preds[m] is not None:
            cols = np.asarray(unit_types) == t
            X[:, cols] = np.asarray(preds[m])[:, cols]
    return X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jc", type=Path, required=True)
    ap.add_argument("--variant", choices=["A", "B"], default="B",
                    help="A: 작은 유형은 가설표대로(e6c0f10). B(2026-12-10 재현 결정): 작은 유형도 2025 유형 안 e13 평균이 "
                         "가장 낮은 모델(결과로 고친 배정, 운이 섞일 수 있음을 보고에 적음). 큰 유형 규칙은 둘이 같음")
    a = ap.parse_args()
    sys.path.insert(0, str(a.jc))
    from src.common_score.scoring import Scorer
    S = Scorer(jc=a.jc, peaks=ROOT / "reports/events_jh/B_peaks_explained.csv",
               source=ROOT / "data/processed/diagnose_source_change.json")
    P = {"ridge v2_final": S.load_dir(a.jc / "heat_ml/common/runs/s4_lag_fill_lastyear", col=COND + "|blend_aligned_level"),
         "ridge_event": S.load_dir(a.jc / "heat_ml/common/runs/s4_lag_fill_lastyear_event", col=COND + "+event|blend_aligned_level")}
    for m in ("ly_level", "recent13", "ets_yoy", "theta_yoy", "fourier"):
        P[m] = S.load_dir(ROOT / "heat_ml/stat/runs" / m / "s4_lag_fill_lastyear")
    for m in ("huber", "lightgbm"):
        sa = S.load_dir(a.jc / "heat_ml/ml/runs" / m / "s4_lag_fill_lastyear")
        P[m] = sa
        P[m + "_blend"] = {o: (v + P["ly_level"][o]) / 2 for o, v in sa.items() if o in P["ly_level"]}
    for m in ("v2_ly", "ref_adjust"):
        P[m] = S.load_dir(a.jc / "heat_ml" / m / "runs/s4_lag_fill_lastyear")
    LV = S.builtin_level("fill_lastyear")
    P["baseline_v2"] = {S.weeks[o]: d["baseline_v2"] for o, d in LV.items()}

    types = pd.read_csv(ROOT / "data/processed/types/cause_types_by_origin.csv", dtype={"unit": str}, parse_dates=["origin"])
    types = types.rename(columns={"ctype": "type"})[["origin", "unit", "type"]]
    types["type"] = types.type.map(NAMES)
    tmap = {o: g.set_index("unit").type for o, g in types.groupby("origin")}

    # --- 큰 유형 고르기 (수준, 2025 전체 시점) -------------------------------------------------------------------------
    cands = {k: v for k, v in P.items() if k != "baseline_v2"}
    lv = S.score_level(cands, "fill_lastyear", types=types)
    selection = {}
    for t in LARGE:
        sub = lv[lv.type.eq(t)].assign(type="all")
        res = {}
        for c in sorted(lv.candidate.unique()):
            if c in (CHAMP["level"], "gate x=0.40"):
                continue
            r = S.judge(sub, "fill_lastyear", c, CHAMP["level"], "e13_median", higher=False, margin=MIN_DIFF)
            if r:
                res[c] = r
        ok = {c: r for c, r in res.items() if r["replaces"]}
        pick = min(ok, key=lambda c: ok[c]["mean"][0]) if ok else CHAMP["level"]
        selection[t] = {"pick": pick, "passed": sorted(ok), "results": res}
    small = dict(HYPOTHESIS)
    if a.variant == "B":
        bt = lv[lv.type.isin(list(HYPOTHESIS)) & ~lv.candidate.eq("gate x=0.40")].groupby(["type", "candidate"]).e13_median.mean()
        for t in HYPOTHESIS:
            small[t] = bt.loc[t].idxmin()
            selection[t] = {"pick": small[t], "by": "2025 유형 안 e13 평균 최저 (B, 결과로 고친 배정)",
                            "means": bt.loc[t].sort_values().round(5).to_dict()}
    assign = {"level": {**small, **{t: selection[t]["pick"] for t in LARGE}},
              "emerging": {**small, **{t: CHAMP["emerging"] for t in LARGE}}}

    # --- 합친 예측 -----------------------------------------------------------------------------------------------------
    out_judge = {}
    routed = {}
    for area in ("level", "emerging"):
        champ = P[CHAMP[area]]
        R = {}
        for o, base in champ.items():
            if o not in tmap:
                continue
            ty = tmap[o].reindex(S.dongs).to_numpy()
            X = base.copy()
            for t, m in assign[area].items():
                src = P[m].get(o)
                if src is None:
                    continue
                cols = ty == t
                X[:, cols] = src[:, cols]
            R[o] = X
        routed[area] = R
        d = ROOT / f"heat_ml/types/runs/routed{'' if a.variant == 'A' else '_B'}_{area}/s4_lag_fill_lastyear"
        d.mkdir(parents=True, exist_ok=True)
        for o, X in R.items():
            wk = pd.date_range(o + pd.Timedelta(weeks=1), periods=13, freq="W-SUN")
            f = pd.DataFrame(X, columns=S.dongs).assign(week_end=wk, h=range(1, 14)).melt(
                id_vars=["week_end", "h"], var_name="unit", value_name="pred")
            f.insert(0, "origin", o)
            f[["origin", "unit", "week_end", "h", "pred"]].to_csv(d / f"ridge_{o.date()}.csv.gz", index=False, compression="gzip")

    em = S.score_emerging({"ridge v2_final": P["ridge v2_final"], "ref_adjust": P["ref_adjust"], "routed": routed["emerging"]},
                          "fill_lastyear")
    lvl = S.score_level({"v2_ly": P["v2_ly"], "routed": routed["level"]}, "fill_lastyear")
    out_judge["emerging_routed_vs_ridge"] = S.judge(em, "fill_lastyear", "routed", "ridge v2_final", "P@10_clean", True, 0.02, "spearman_clean")
    out_judge["emerging_ref_adjust_vs_ridge"] = S.judge(em, "fill_lastyear", "ref_adjust", "ridge v2_final", "P@10_clean", True, 0.02, "spearman_clean")
    out_judge["level_routed_vs_baseline_v2"] = S.judge(lvl, "fill_lastyear", "routed", "baseline_v2", "e13_median", False, MIN_DIFF)
    out_judge["level_gate_vs_baseline_v2"] = S.judge(lvl, "fill_lastyear", "gate x=0.40", "baseline_v2", "e13_median", False, MIN_DIFF)
    out_judge["level_v2_ly_vs_baseline_v2"] = S.judge(lvl, "fill_lastyear", "v2_ly", "baseline_v2", "e13_median", False, MIN_DIFF)

    rep = ROOT / "reports/types_exp4"
    rep.mkdir(parents=True, exist_ok=True)
    (rep / f"routing_selection_{a.variant}.json").write_text(json.dumps(selection, ensure_ascii=False, indent=1, default=str))
    (rep / f"routing_judge_{a.variant}.json").write_text(json.dumps(out_judge, ensure_ascii=False, indent=1, default=str))
    em.to_csv(rep / f"routing_emerging_{a.variant}.csv", index=False)
    lvl.to_csv(rep / f"routing_level_{a.variant}.csv", index=False)
    import yaml
    (ROOT / "config/type_routing_assignment.yaml").write_text(yaml.safe_dump({
        "note": "실험 4 유형별 맞춤 모델 배정 (2025로 정함, 2026 시험에 그대로 씀). 유형: data/processed/types/cause_types_by_origin.csv "
                "규칙(src/gt_types/cause_types.py)을 2026 시점마다 다시 계산. 배정된 모델 예측이 없으면 그 영역 챔피언.",
        "variant": a.variant, "small_types": small, "small_types_hypothesis_A": HYPOTHESIS, "large_types_selected_on_2025_level": {t: selection[t]["pick"] for t in LARGE},
        "assignment": assign, "champions": CHAMP, "level_min_diff": MIN_DIFF}, allow_unicode=True, sort_keys=False))
    print(json.dumps({t: {k: v for k, v in s.items() if k != "results"} for t, s in selection.items()}, ensure_ascii=False))
    print(json.dumps(out_judge, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
