# Where the level error concentrates (baseline_v2, 2026-12-05)

`src/review/error_concentration.py`. 40 level origins, 424 dongs, 13 weeks, S4 input, raw truth, masked weeks not
scored, data to 2025-08, no publication lag. Pooled weekly WAPE 7.40% (mean over origins 7.47%).

| | share of all weeks or dongs | share of total absolute error |
|---|---|---|
| worst 1% of dong-weeks | 1% | 13.7% |
| worst 10% of dong-weeks | 10% | 50.5% |
| worst 10 dongs | 2.4% | 16.2% |
| worst 42 dongs | 10% | 40.0% |
| spike / dip weeks (raw value > +25% or < -20% from neighbours) | 2.6% | 11.0% |

- WAPE without spike / dip weeks: 6.85%.
- Error of the 13-week mean per dong-origin: median 4.7%, 80.6% within 10%. Weekly WAPE per dong-origin: median 6.1%.
- A dong's error persists: rank correlation of dong WAPE between the first and second half of origins 0.48. Second-half
  WAPE by first-half quintile (best to worst): 5.3, 5.7, 6.2, 7.4, 11.8%.

So the average is driven by a small set of dongs and weeks; the same dongs stay hard, which means the system can know in
advance where it cannot predict well.
