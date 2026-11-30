"""Tables for REPORT_2026-11-30 from heat_dl.score_common output.

python -m heat_dl.summarize_common --runs heat_dl/runs/s4_masked
Writes <runs>/scores/*.csv and summary.json. Means are over origins; seed std = std over the 3 seeds of the
origin-mean metric of each single-seed model; wins are counted per origin (ties counted separately).
Non-overlapping subsets: origins grouped by (week index mod 13), so origins in one group are 13 weeks apart and
their target windows do not overlap.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .s4 import Masked, S4Panel

DEFAULT = "1:1 default(학습 없음)"
BLEND = "blend(4주 변화+0.25×기저 단계)"
RIDGE = "ref|ridge(준혁 v2_final, blend_aligned_level)"
PERIODS = (("2024-03~09", "2024-03-01", "2024-09-30"), ("2024-10~2025-01", "2024-10-01", "2025-01-31"),
           ("2025-02~05", "2025-02-01", "2025-06-30"))


def base_name(c):
    return c.rsplit("|", 1)[0] if c.startswith("dl|") and c.rsplit("|", 1)[1].startswith("seed") else c


def seed_std(frame, metric):
    """{model: std over seeds of the origin-mean metric}"""
    seeds = frame.loc[frame.candidate.str.contains(r"\|seed")]
    per = seeds.groupby("candidate")[metric].mean()
    return per.groupby(per.index.map(base_name)).std().to_dict()


def wins(frame, metric, ref, lower_better):
    piv = frame.pivot_table(index="origin", columns="candidate", values=metric)
    out = {}
    for c in piv.columns:
        if c == ref or "|seed" in c:
            continue
        d = (piv[c] - piv[ref]).dropna()
        if lower_better:
            d = -d
        out[c] = (int((d > 1e-9).sum()), int((d.abs() <= 1e-9).sum()), int((d < -1e-9).sum()))
    return out


def nonoverlap(frame, metric, ref, lower_better, index):
    piv = frame.pivot_table(index="origin", columns="candidate", values=metric)
    groups = pd.Series([index[o] % 13 for o in piv.index], index=piv.index)
    rows = []
    for c in piv.columns:
        if c == ref or "|seed" in c:
            continue
        d = piv[c] - piv[ref]
        d = -d if lower_better else d
        per = d.groupby(groups).agg(lambda x: ((x > 1e-9).sum(), (x.abs() <= 1e-9).sum(), (x < -1e-9).sum(), len(x)))
        better_groups = sum(b > w for b, t, w, n in per)
        worse_groups = sum(w > b for b, t, w, n in per)
        rows.append({"candidate": c, "vs": ref, "groups": len(per), "origins_per_group": "/".join(str(x[3]) for x in per),
                     "groups_more_wins": better_groups, "groups_more_losses": worse_groups,
                     "groups_even": len(per) - better_groups - worse_groups,
                     "mean_diff_by_group_min": float(d.groupby(groups).mean().min()),
                     "mean_diff_by_group_max": float(d.groupby(groups).mean().max())})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, required=True)
    args = ap.parse_args()
    sc = args.runs / "scores"
    lv = pd.read_csv(sc / "level_by_origin.csv")
    em = pd.read_csv(sc / "emerging_by_origin.csv")
    M = Masked(S4Panel())
    index = {str(w.date()): i for i, w in enumerate(M.weeks)}
    o13 = [str(M.weeks[o].date()) for o in M.origins(13)]
    summary = {"origins_13": len(o13)}

    # ---- level, 13 weeks, 34 origins
    L = lv.loc[lv.h.astype(str).eq("13")]
    main = L.loc[L.scope.eq("masked") & L.transfer.eq("with_transfer")]
    full = main.groupby("candidate").origin.nunique()
    cands = [c for c in full.index if full[c] == len(o13)]
    tab = pd.DataFrame({
        "origins": full[cands],
        "wape_masked": main.loc[main.candidate.isin(cands)].groupby("candidate").wape.mean(),
        "wape_all_weeks": L.loc[L.scope.eq("all_weeks") & L.transfer.eq("with_transfer") & L.candidate.isin(cands)]
        .groupby("candidate").wape.mean(),
        "wape_masked_notransfer": L.loc[L.scope.eq("masked") & L.transfer.eq("notransfer") & L.candidate.isin(cands)]
        .groupby("candidate").wape.mean(),
    })
    sd = seed_std(main, "wape")
    tab["seed_std"] = tab.index.map(lambda c: sd.get(c, np.nan))
    for ref, label in ((DEFAULT, "vs_default"), (RIDGE, "vs_ridge")):
        if ref in cands:
            w = wins(main.loc[main.candidate.isin(cands)], "wape", ref, True)
            tab[f"{label}_better/tie/worse"] = tab.index.map(lambda c: "/".join(map(str, w[c])) if c in w else "")
    for lo_hi in ("1-4", "5-8", "9-13"):
        b = lv.loc[lv.h.astype(str).eq(lo_hi) & lv.candidate.isin(cands)]
        tab[f"wape_h{lo_hi}"] = b.groupby("candidate").wape.mean()
    tab = tab.loc[~tab.index.str.contains(r"\|seed")].sort_values("wape_masked")
    tab.round(3).to_csv(sc / "table_level_13w.csv", encoding="utf-8-sig")
    print(tab.round(2).to_string())
    summary["level_13w"] = tab.round(3).reset_index().to_dict("records")

    # period breakdown (level)
    main_ = main.loc[main.candidate.isin(cands) & ~main.candidate.str.contains(r"\|seed")].copy()
    main_["period"] = pd.cut(pd.to_datetime(main_.origin), [pd.Timestamp(a) for a in
                             ("2024-03-01", "2024-10-01", "2025-02-01", "2025-07-01")], labels=[p[0] for p in PERIODS])
    lp = main_.pivot_table(index="candidate", columns="period", values="wape", aggfunc="mean", observed=True)
    lp["origins"] = str(main_.groupby("period", observed=True).origin.nunique().to_dict())
    lp.round(3).to_csv(sc / "table_level_by_period.csv", encoding="utf-8-sig")

    # ---- level, 4 / 8 weeks (origins where every candidate exists)
    for h in ("4", "8"):
        part = lv.loc[lv.h.astype(str).eq(h) & lv.scope.eq("masked") & lv.transfer.eq("with_transfer")
                      & ~lv.candidate.str.contains(r"\|seed")]
        have = part.groupby("candidate").origin.nunique()
        n_all = part.origin.nunique()
        sub = part.loc[part.candidate.isin([c for c in cands if c in have.index])]
        common = set.intersection(*[set(g.origin) for _, g in sub.groupby("candidate")])
        t = sub.loc[sub.origin.isin(common)].groupby("candidate").wape.mean().sort_values()
        t.round(3).to_csv(sc / f"table_level_{h}w.csv", encoding="utf-8-sig")
        summary[f"level_{h}w"] = {"origins_jaemin": int(n_all), "origins_scored_here": len(common), "wape": t.round(3).to_dict()}

    # ---- emerging
    for h in (13, 8, 4):
        E = em.loc[em.h.eq(h)]
        n_all = E.origin.nunique()
        out = {}
        for tr in ("with_transfer", "notransfer"):
            e = E.loc[E.transfer.eq(tr)]
            have = e.groupby("candidate").origin.nunique()
            if h == 13:
                keep = [c for c in have.index if have[c] == n_all]
                origins = sorted(e.origin.unique())
            else:                                   # DL forecasts exist only at the 13-week origins
                origins = sorted(set(e.origin) & set(o13))
                keep = [c for c in have.index if set(origins) <= set(e.loc[e.candidate.eq(c)].origin)]
            e = e.loc[e.candidate.isin(keep) & e.origin.isin(origins)]
            t = e.groupby("candidate")[["P@10", "spearman", "top10_in_top20"]].mean()
            sp, sp2 = seed_std(e, "P@10"), seed_std(e, "spearman")
            t["seed_std_P@10"] = t.index.map(lambda c: sp.get(c, np.nan))
            t["seed_std_spearman"] = t.index.map(lambda c: sp2.get(c, np.nan))
            w1, w2 = wins(e, "P@10", BLEND, False), wins(e, "spearman", BLEND, False)
            t["P@10_vs_blend_b/t/w"] = t.index.map(lambda c: "/".join(map(str, w1[c])) if c in w1 else "")
            t["spearman_vs_blend_b/t/w"] = t.index.map(lambda c: "/".join(map(str, w2[c])) if c in w2 else "")
            t["origins"] = len(origins)
            t = t.loc[~t.index.str.contains(r"\|seed")].sort_values("spearman", ascending=False)
            t.round(3).to_csv(sc / f"table_emerging_{h}w_{tr}.csv", encoding="utf-8-sig")
            out[tr] = t.round(3).reset_index().to_dict("records")
            if tr == "with_transfer":
                print(h, len(origins), "of", n_all)
                print(t.round(3).to_string())
                if h == 13:
                    e2 = e.loc[~e.candidate.str.contains(r"\|seed")].copy()
                    e2["period"] = pd.cut(pd.to_datetime(e2.origin), [pd.Timestamp(a) for a in
                                          ("2024-03-01", "2024-10-01", "2025-02-01", "2025-07-01")],
                                          labels=[p[0] for p in PERIODS])
                    ep = e2.pivot_table(index="candidate", columns="period", values="P@10", aggfunc="mean", observed=True)
                    ep.round(3).to_csv(sc / "table_emerging_13w_by_period.csv", encoding="utf-8-sig")
                    no = pd.concat([nonoverlap(e, "P@10", BLEND, False, index).assign(metric="P@10"),
                                    nonoverlap(e, "spearman", BLEND, False, index).assign(metric="spearman")])
                    no.round(4).to_csv(sc / "nonoverlap_emerging_vs_blend.csv", index=False, encoding="utf-8-sig")
        summary[f"emerging_{h}w"] = {"origins_jaemin": int(n_all), **out}
    no_level = pd.concat([nonoverlap(main.loc[main.candidate.isin(cands)], "wape", DEFAULT, True, index),
                          nonoverlap(main.loc[main.candidate.isin(cands)], "wape", RIDGE, True, index)
                          if RIDGE in cands else pd.DataFrame()])
    no_level.round(4).to_csv(sc / "nonoverlap_level.csv", index=False, encoding="utf-8-sig")

    # ---- ablation, paired per origin
    rows = []
    for m in ("gru", "mlp", "linear"):
        for x, y in (("a", "b"), ("b", "c"), ("a", "c")):
            ca, cb = f"dl|{x}|{m}", f"dl|{y}|{m}"
            for kind, frame, metric, lower in (("level", main, "wape", True),
                                               ("emerging", em.loc[em.h.eq(13) & em.transfer.eq("with_transfer")], "P@10", False),
                                               ("emerging", em.loc[em.h.eq(13) & em.transfer.eq("with_transfer")], "spearman", False)):
                piv = frame.pivot_table(index="origin", columns="candidate", values=metric)
                if ca not in piv or cb not in piv:
                    continue
                d = (piv[cb] - piv[ca]).dropna()
                good = -d if lower else d
                rows.append({"model": m, "from": x, "to": y, "metric": metric, "origins": len(d), "mean_diff": d.mean(),
                             "better/tie/worse": f"{(good > 1e-9).sum()}/{(good.abs() <= 1e-9).sum()}/{(good < -1e-9).sum()}"})
    ab = pd.DataFrame(rows)
    ab.round(4).to_csv(sc / "ablation_paired.csv", index=False, encoding="utf-8-sig")
    print(ab.round(4).to_string())
    summary["ablation"] = ab.round(4).to_dict("records")
    (sc / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
