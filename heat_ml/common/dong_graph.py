"""Adjacency graph of the 426 panel units for dl_graph (config/dl_plan.yaml), built before any model run.

python -m heat_ml.common.dong_graph

Rule (plan): boundaries data/external/geo/emd_20251231.parquet merged to the panel units (a unit made of several
2025 dongs is their union), the Han river (han_river_5179.parquet) removed, two units adjacent when their land
shares at least 1 m of border. Bridges are not added. A unit without neighbours keeps only itself.
Placebo: the same graph rewired with degree-preserving double edge swaps (seed 42), one graph for every origin.

Writes heat_ml/common/graph/edges.csv, edges_placebo.csv and reports/dl_v2/graph_neighbors.csv.
"""

from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import shapely
from shapely.strtree import STRtree

from heat_dl.s4 import S4Panel

ROOT = Path(__file__).resolve().parents[2]
GEO = ROOT / "data/external/geo"
OUT = Path(__file__).resolve().parent / "graph"
REPORT = ROOT / "reports/dl_v2"
SHARED_M = 1.0
MERGED = {"11230536": ("11230515", "11230533")}       # 용신동 in the panel = two 2025 dongs
SEED = 42


def unit_polygons(units):
    emd = pd.read_parquet(GEO / "emd_20251231.parquet")
    emd = emd.loc[emd.sidocd.astype(str).str.startswith("11")].copy()
    emd["code"] = emd.emdcd.astype(str).str[:8]
    geom = dict(zip(emd.code, shapely.from_wkb(emd.geom.to_numpy())))
    names = dict(zip(emd.code, emd.emdnm))
    river = shapely.union_all(shapely.from_wkb(pd.read_parquet(GEO / "han_river_5179.parquet").geometry.to_numpy()))
    polys, labels = [], []
    for u in units:
        parts = MERGED.get(u, (u,))
        missing = [p for p in parts if p not in geom]
        if missing:
            raise KeyError(f"No boundary for {u} ({missing})")
        polys.append(shapely.union_all([geom[p] for p in parts]).difference(river))
        labels.append("·".join(names[p] for p in parts))
    return polys, labels


def adjacency(polys):
    tree = STRtree(polys)
    edges = []
    for i, a in enumerate(polys):
        for j in tree.query(a.buffer(SHARED_M)):
            if j <= i:
                continue
            shared = a.boundary.intersection(polys[j].buffer(SHARED_M / 2)).length
            if shared >= SHARED_M:
                edges.append((i, j, round(float(shared), 1)))
    return edges


def placebo(n, edges):
    g = nx.Graph()
    g.add_nodes_from(range(n))
    g.add_edges_from((i, j) for i, j, _ in edges)
    m = g.number_of_edges()
    nx.double_edge_swap(g, nswap=10 * m, max_tries=1000 * m, seed=SEED)
    return sorted(tuple(sorted(e)) for e in g.edges())


def main():
    units = list(S4Panel().units)
    polys, labels = unit_polygons(units)
    edges = adjacency(polys)
    fake = placebo(len(units), edges)
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([(units[i], units[j], s) for i, j, s in edges], columns=["unit_a", "unit_b", "shared_m"]) \
        .to_csv(OUT / "edges.csv", index=False)
    pd.DataFrame([(units[i], units[j]) for i, j in fake], columns=["unit_a", "unit_b"]).to_csv(OUT / "edges_placebo.csv", index=False)
    deg = np.zeros(len(units), int)
    deg_p = np.zeros(len(units), int)
    for i, j, _ in edges:
        deg[i] += 1; deg[j] += 1
    for i, j in fake:
        deg_p[i] += 1; deg_p[j] += 1
    same = len({(i, j) for i, j, _ in edges} & set(fake))
    table = pd.DataFrame({"unit": units, "name": labels, "neighbours": deg, "neighbours_placebo": deg_p})
    table.to_csv(REPORT / "graph_neighbors.csv", index=False, encoding="utf-8-sig")
    print(f"units {len(units)}, edges {len(edges)}, placebo edges {len(fake)} (shared with real {same})")
    print("neighbours:", table.neighbours.describe().round(2).to_dict())
    print("no neighbours:", table.loc[table.neighbours.eq(0), ["unit", "name"]].values.tolist())
    print("degrees preserved:", bool((deg == deg_p).all()))


if __name__ == "__main__":
    main()
