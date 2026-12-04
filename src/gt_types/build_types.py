"""동 유형 묶기 (config/type_plan.yaml). 2024-03-24까지 자료만 쓴다.
출력: data/processed/types/dong_types.csv (unit, k3, k4, k5, k6), type_features.csv, type_summary.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from heat_dl.s4 import S4_TARGET, S4Panel
from heat_ml.festival import festival_offset
from heat_ml.semester import semester_calendar

ROOT = Path("/home/claude/heat")
OUT = ROOT / "data/processed/types"
CUT = pd.Timestamp("2024-03-24")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    panel = S4Panel(S4_TARGET)
    H = panel.corrected(CUT).loc[:CUT]
    H = H.loc[:, H.notna().sum() > 40]
    share = np.log(H.div(H.sum(axis=1), axis=0).clip(lower=1e-9))
    y23 = share.loc["2023-01-01":"2023-12-31"]
    blocks = y23.groupby(np.arange(len(y23)) // 4).mean()
    shape = (blocks - blocks.mean()).T                                   # 단위 × 13
    pcs = PCA(n_components=3, random_state=0).fit_transform(StandardScaler().fit_transform(shape.fillna(0)))
    cen = share.rolling(13, center=True, min_periods=9).mean()
    dev = share - cen
    fest = [w for w in share.index if (festival_offset(w) or (None, None))[1] == 0]
    insem = semester_calendar(share.index)["in_semester"].astype(bool).to_numpy()
    feats = pd.DataFrame({"pc1": pcs[:, 0], "pc2": pcs[:, 1], "pc3": pcs[:, 2],
                          "festival": dev.loc[fest].mean().reindex(shape.index),
                          "semester": (y23[insem[:len(y23)]].mean() - y23[~insem[:len(y23)]].mean()).reindex(shape.index),
                          "volatility": share.diff().std().reindex(shape.index),
                          "size": np.log(H.mean()).reindex(shape.index)}, index=shape.index).fillna(0)
    Z = StandardScaler().fit_transform(feats)
    types = pd.DataFrame(index=feats.index)
    inertia = {}
    for k in (3, 4, 5, 6):
        km = KMeans(n_clusters=k, n_init=20, random_state=0).fit(Z)
        types[f"k{k}"] = km.labels_; inertia[k] = round(float(km.inertia_), 1)
    types.index.name = "unit"
    types.to_csv(OUT / "dong_types.csv"); feats.to_csv(OUT / "type_features.csv")
    summ = {"units": len(types), "cut": str(CUT.date()), "festival_weeks": [str(w.date()) for w in fest], "inertia": inertia,
            "sizes": {k: types[k].value_counts().sort_index().tolist() for k in types},
            "k4_feature_means": feats.groupby(types.k4).mean().round(3).to_dict(orient="index")}
    json.dump(summ, open(OUT / "type_summary.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
