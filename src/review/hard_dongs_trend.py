"""Quarterly Seoul-share index (2023 mean = 1, S4 input, anomaly weeks dropped) of the hard dongs that have no transfer, no
event venue and no non-seasonal step in steps.csv (2026-12-05). Shows whether their level moved gradually.
Usage: python src/review/hard_dongs_trend.py <codex_root>
"""
import sys, pandas as pd
sys.path.insert(0, "src/gt_refine"); import panel as P
weeks, dongs, W, C = P.load_weekly_extended(sys.argv[1]); mask = P.anomaly_mask(weeks)
t = pd.read_csv("reports/review/hard_dongs.csv", dtype={"dong": str}).head(42)
st = pd.read_csv("data/processed/steps/steps.csv", dtype={"dong": str}); sd = set(st[st.kind != "seasonal"].dong)
oth = t[(~t.transfer) & (~t.event_venue) & (~t.dong.isin(sd))]
q = pd.Series([f"{w.year}Q{(w.month - 1) // 3 + 1}" for w in weeks]); ok = ~mask
qs = pd.DataFrame((C / C.sum(1, keepdims=True))[ok], columns=dongs).groupby(q[ok].values).mean()
qs = qs.div(qs.loc[["2023Q1", "2023Q2", "2023Q3", "2023Q4"]].mean())
out = qs.loc[["2023Q2", "2023Q4", "2024Q1", "2024Q2", "2024Q4", "2025Q1", "2025Q2", "2025Q3"], oth.dong].T
out.index = oth.name.values; out.insert(0, "bias", oth.bias.values)
print(out.to_string(float_format=lambda v: f"{v:.2f}"))
