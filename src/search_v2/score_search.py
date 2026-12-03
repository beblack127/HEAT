"""검색 후보 채점 (config/search_plan.yaml decision). heat_ml/common/score_rule.py의 함수를 그대로 쓴다.

python -m src.search_v2.score_search --runs runs/search_v2/V0 --name V0 [--level] --out reports/search_v2/V0
- 후보: ridge v2_final + 검색 (blend_aligned_level)  / champion: 준혁 ridge v2_final (heat_ml/common/runs/<보정>/)
- blend는 S4에서 다시 계산(Masked.baselines)
- 판정: champion 대비 조건 1~4 (S4) + 조건 5 개정안(보정 4가지 중 3가지 이상에서 부트스트랩 0 초과 ≥ 0.80)
  참고: 원래 조건 5(방향), 설정 선택과 겹치지 않는 11개 시점(목표가 2024-10-27 전에 끝남), blend 대비
- 집계 이동 동 제외(notransfer)가 주 결과. transfers.csv는 jaemin 0d1c97c와 같은 파일
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from heat_dl.s4 import Masked, S4Panel, spearman, topk
from heat_ml.common.score_rule import COND, H, CORR, baseline_v2, blocks, load_runs, mat, mbb
from heat_ml.search import SEARCH_COLUMNS

ROOT = Path(__file__).resolve().parents[2]
CHAMP = ROOT / "heat_ml/common/runs"
CAND_COL = f"{COND}{''.join('+' + c for c in SEARCH_COLUMNS)}|blend_aligned_level"
CHAMP_COL = f"{COND}|blend_aligned_level"
CUT = pd.Timestamp("2024-10-27")


def emerging_rows(M, cand_dir, units, jcols):
    rows = []
    for corr, label in CORR.items():
        cand = load_runs(cand_dir / corr) if (cand_dir / corr).exists() else {}
        champ = load_runs(CHAMP / corr)
        for o in M.origins(H):
            origin = M.weeks[o]
            if origin not in cand:
                continue
            g, _ = M.truth(o, H)
            preds = {"candidate": M.predicted_change(o, H, mat(cand[origin], CAND_COL, units)[:, jcols]),
                     "champion": M.predicted_change(o, H, mat(champ[origin], CHAMP_COL, units)[:, jcols])}
            if corr == "s4":
                preds["blend"] = M.baselines(o, H)["blend(4주 변화+0.25×기저 단계)"]
            aff = M.transfer_affected(o, H)
            target_end = M.weeks[o + H]
            for tr, km in (("with_transfer", np.ones(len(g), bool)), ("notransfer", ~np.isin(M.kdongs, list(aff)))):
                gg, tt = g[km], topk(g[km])
                for name, p in preds.items():
                    rows.append({"correction": label, "transfer": tr, "origin": origin, "target_end": target_end,
                                 "candidate": name, "P@10": len(topk(p[km]) & tt) / len(tt), "spearman": spearman(p[km], gg)})
    return pd.DataFrame(rows)


def compare(part, a, b):
    p = part.pivot_table(index="origin", columns="candidate", values=["P@10", "spearman"]).dropna()
    d = (p["P@10"][a] - p["P@10"][b]).to_numpy()
    lo, hi, share = mbb(d)
    return {"origins": len(d), "P@10": [round(float(p["P@10"][a].mean()), 4), round(float(p["P@10"][b].mean()), 4)],
            "spearman": [round(float(p["spearman"][a].mean()), 4), round(float(p["spearman"][b].mean()), 4)],
            "origins_better_equal_worse": [int((d > 1e-9).sum()), int((abs(d) <= 1e-9).sum()), int((d < -1e-9).sum())],
            "blocks_better_equal_worse": blocks(list(p.index), d),
            "bootstrap_95": [round(lo, 4), round(hi, 4)], "bootstrap_share_above_0": round(share, 3)}


def decide(em, tr):
    part = em.loc[em.transfer.eq(tr)]
    per = {lab: compare(part.loc[part.correction.eq(lab)], "candidate", "champion")
           for lab in CORR.values() if (part.correction.eq(lab) & part.candidate.eq("candidate")).any()}
    s4 = per["S4"]
    full = len(per) == 4
    checks = {"1_mean_P@10_higher": s4["P@10"][0] > s4["P@10"][1],
              "2_bootstrap_share>=0.90": s4["bootstrap_share_above_0"] >= 0.90,
              "3_blocks_won>=lost": s4["blocks_better_equal_worse"][0] >= s4["blocks_better_equal_worse"][2],
              "4_spearman_not_lower_by_0.01": s4["spearman"][0] - s4["spearman"][1] >= -0.01,
              "5_revised_bootstrap>=0.80_in_>=3_of_4": (sum(v["bootstrap_share_above_0"] >= 0.80 for v in per.values()) >= 3) if full else None}
    ref = {"5_original_same_sign_>=3_of_4": (sum(v["P@10"][0] > v["P@10"][1] for v in per.values()) >= 3) if full else None}
    s4part = part.loc[part.correction.eq("S4")]
    clean = s4part.loc[s4part.target_end < CUT]
    return {"by_correction": per, "checks": {k: (bool(v) if v is not None else None) for k, v in checks.items()},
            "replaces_champion": all(v is True for v in checks.values()) if full else "incomplete (S4 only)",
            "reference": ref,
            "S4_11_clean_origins_vs_champion": compare(clean, "candidate", "champion"),
            "S4_vs_blend": compare(s4part, "candidate", "blend"),
            "S4_champion_vs_blend": compare(s4part, "champion", "blend")}


def level(M, cand_dir, units):
    cand, champ = load_runs(cand_dir / "s4"), load_runs(CHAMP / "s4")
    jcols = [units.index(d) for d in M.dongs]
    v2 = baseline_v2(M)
    rows = []
    for o, F in v2.items():
        origin = M.weeks[o]
        if origin not in cand:
            continue
        t = np.arange(o + 1, o + H + 1)
        Y, wk = M.W[t], ~M.mask[t]
        notr = ~np.isin(M.dongs, list(M.transfer_affected(o, H)))
        sel = wk[:, None] & notr[None, :] & np.isfinite(F)
        for name, P in (("baseline_v2", F), ("champion", mat(champ[origin], CHAMP_COL, units)[:, jcols]),
                        ("candidate", mat(cand[origin], CAND_COL, units)[:, jcols])):
            rows.append({"origin": origin, "candidate": name, "abs_err": float(np.abs(Y - P)[sel].sum()), "actual": float(Y[sel].sum())})
    lv = pd.DataFrame(rows)
    lv["wape"] = 100 * lv.abs_err / lv.actual
    p = lv.pivot_table(index="origin", columns="candidate", values="wape")
    d = (p["baseline_v2"] - p["candidate"]).to_numpy()
    lo, hi, share = mbb(d)
    bl = blocks(list(p.index), d)
    return lv, {"origins": len(p), "mean_wape": {c: round(float(p[c].mean()), 3) for c in p},
                "candidate_vs_baseline_v2": {"bootstrap_share_above_0": round(share, 3), "blocks_better_equal_worse": bl,
                                             "replaces_baseline_v2": bool(d.mean() > 0 and share >= 0.90 and bl[0] >= bl[2])}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--level", action="store_true")
    ap.add_argument("--cols", default=None, help="검색 대신 추가한 열(쉼표). 예: rev_yoy26,rev_yoy39")
    a = ap.parse_args()
    global CAND_COL
    if a.cols:
        CAND_COL = f"{COND}{''.join('+' + c for c in a.cols.split(','))}|blend_aligned_level"
    a.out.mkdir(parents=True, exist_ok=True)
    panel = S4Panel()
    M = Masked(panel)
    units = list(panel.units)
    jcols = [units.index(d) for d in M.dongs]
    em = emerging_rows(M, a.runs, units, jcols)
    em.to_csv(a.out / "emerging_by_origin.csv", index=False, encoding="utf-8-sig")
    out = {"name": a.name, "candidate_column": CAND_COL,
           "emerging": {tr: decide(em, tr) for tr in ("notransfer", "with_transfer")}}
    if a.level:
        lv, out["level"] = level(M, a.runs, units)
        lv.to_csv(a.out / "level_by_origin.csv", index=False, encoding="utf-8-sig")
    (a.out / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
