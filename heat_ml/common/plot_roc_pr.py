"""ROC and PR curves for the emerging forecast: 준혁 ridge (v2_final) vs 재민 blend, 13 weeks ahead.

python -m heat_ml.common.plot_roc_pr

Same setting as score_rule (config/selection_rule.yaml): S4 input, 재민 masked truth, 34 masked origins, size floor
(318 dongs) minus the dongs with a clear count transfer. Positive = the dong is in the true top 10% at that origin.
Scores: ridge blend_aligned_level share change (heat_ml/common/runs/s4) and 재민 blend (4주 변화 + 0.25 x 기저 단계).

Curves are per-origin curves averaged on a common grid (ROC: mean TPR at each FPR; PR: mean precision at each recall,
interpolated precision). AUCs are per-origin means; the spread over origins is in roc_pr_by_origin.csv (bands were
left out: the two models' bands overlap almost everywhere and hide the curves).
This is a supplementary view: the selection rule's metrics (P@10, rank correlation) are unchanged.

Writes reports/ml_common/roc_pr_13w.png, roc_pr_by_origin.csv, ROC_PR_2026-12-03.md (the md is written by hand).
"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from heat_dl.s4 import Masked, S4Panel, topk  # noqa: E402

from .score_rule import load_runs, mat  # noqa: E402
from .site_ridge import BLEND, NAME  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/ml_common"
H = 13
GRID = np.linspace(0, 1, 201)
# reference palette slots 1-2 (validated: CVD dE 27, normal-vision dE 35, contrast >= 3:1 on white)
COLORS = {"ridge": "#257de0", "blend": "#f47230"}
LABELS = {"ridge": "준혁 ridge (v2_final)", "blend": "blend (재민 기준선)"}
INK, INK2, GRIDC = "#191919", "#666666", "#e7e7e7"


def korean_font():
    for name in ("Malgun Gothic", "AppleGothic", "NanumGothic"):
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False


def collect():
    s4 = S4Panel()
    M = Masked(s4)
    units = list(s4.units)
    jcols = [units.index(d) for d in M.dongs]
    ml = load_runs(ROOT / "heat_ml/common/runs/s4")
    rows, curves = [], {k: {"tpr": [], "prec": []} for k in COLORS}
    for o in M.origins(H):
        g, _ = M.truth(o, H)
        keep = ~np.isin(M.kdongs, list(M.transfer_affected(o, H)))
        y = np.zeros(keep.sum(), int)
        y[list(topk(g[keep]))] = 1
        scores = {"ridge": M.predicted_change(o, H, mat(ml[M.weeks[o]], f"{NAME}|blend_aligned_level", units)[:, jcols])[keep],
                  "blend": M.baselines(o, H)[BLEND][keep]}
        row = {"origin_week": (M.weeks[o] - pd.Timedelta(days=6)).date(), "dongs": int(keep.sum()), "positives": int(y.sum())}
        for k, s in scores.items():
            fpr, tpr, _ = roc_curve(y, s)
            curves[k]["tpr"].append(np.interp(GRID, fpr, tpr))
            prec, rec, _ = precision_recall_curve(y, s)
            prec = np.maximum.accumulate(prec)            # interpolated precision (rec is decreasing here)
            curves[k]["prec"].append(np.interp(GRID, rec[::-1], prec[::-1]))
            row[f"{k}_roc_auc"] = round(roc_auc_score(y, s), 4)
            row[f"{k}_pr_auc"] = round(average_precision_score(y, s), 4)
        rows.append(row)
    return pd.DataFrame(rows), curves


def draw(table, curves, path):
    korean_font()
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), dpi=160)
    base_rate = (table.positives / table.dongs).mean()
    for ax, kind in zip(axes, ("roc", "pr")):
        for k, color in COLORS.items():
            mean = np.array(curves[k]["tpr" if kind == "roc" else "prec"]).mean(0)
            if kind == "roc":
                mean[0] = 0
            auc = table[f"{k}_{kind}_auc"].mean()
            ax.plot(GRID, mean, color=color, linewidth=2, label=f"{LABELS[k]}  {'ROC' if kind == 'roc' else 'PR'}-AUC {auc:.3f}")
        if kind == "roc":
            ax.plot([0, 1], [0, 1], color=INK2, linewidth=1.2, linestyle=(0, (4, 3)), label="무작위  0.500")
            ax.set_xlabel("거짓 양성 비율 (안 뜬 동을 떠오름으로 고른 비율)", color=INK2)
            ax.set_ylabel("참 양성 비율 (실제 떠오른 동을 맞힌 비율)", color=INK2)
            ax.set_title("ROC 곡선", loc="left", color=INK, fontsize=13, fontweight="bold")
        else:
            ax.axhline(base_rate, color=INK2, linewidth=1.2, linestyle=(0, (4, 3)), label=f"무작위  {base_rate:.3f}")
            ax.set_xlabel("재현율 (실제 떠오른 동 중 찾아낸 비율)", color=INK2)
            ax.set_ylabel("정밀도 (고른 동 중 실제로 떠오른 비율)", color=INK2)
            ax.set_title("PR 곡선", loc="left", color=INK, fontsize=13, fontweight="bold")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.grid(color=GRIDC, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRIDC)
        ax.tick_params(colors=INK2, labelsize=9)
        ax.legend(loc="lower right" if kind == "roc" else "upper right", frameon=False, fontsize=9, labelcolor=INK)
    n = len(table)
    fig.suptitle(f"떠오름 예측 (13주 앞) · 마스킹 시점 {n}개 평균 · 시점마다 동 {table.dongs.min()}~{table.dongs.max()}곳 중 "
                 f"실제 상위 10% {table.positives.min()}곳이 정답", x=0.01, ha="left", color=INK, fontsize=11)
    fig.text(0.01, 0.01, "선: 시점별 곡선의 평균 (AUC도 시점별 값의 평균)   S4 입력, 집계 이동 동 제외, 2025-08까지 자료",
             color=INK2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main():
    table, curves = collect()
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "roc_pr_by_origin.csv", index=False, encoding="utf-8-sig")
    draw(table, curves, OUT / "roc_pr_13w.png")
    d = table.ridge_roc_auc - table.blend_roc_auc
    p = table.ridge_pr_auc - table.blend_pr_auc
    print(table[[c for c in table if c.endswith("auc")]].mean().round(3).to_dict())
    print("ROC-AUC ridge-blend better/equal/worse", int((d > 0).sum()), int((d == 0).sum()), int((d < 0).sum()))
    print("PR-AUC  ridge-blend better/equal/worse", int((p > 0).sum()), int((p == 0).sum()), int((p < 0).sum()))


if __name__ == "__main__":
    main()
