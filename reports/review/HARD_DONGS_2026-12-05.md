# Which dongs baseline_v2 misses badly, and one fix to test (2026-12-05)

Setting: level forecast baseline_v2, 13 weeks, 40 origins, 424 dongs, S4 input, raw truth, masked weeks dropped, no release lag
(same as `ERROR_CONCENTRATION_2026-12-05.md`). "Hard" = the 42 dongs (10%) with the highest WAPE over all origins.
Code: `src/review/hard_dongs.py` (traits, `hard_dongs.csv`), `src/review/hard_dongs_level.py` (variants). Outputs: `hard_dongs_out.txt`, `hard_dongs_level_out.txt`.

## 1. What the hard dongs share

| | hard 42 | rest 382 | Spearman with WAPE (424) |
|---|---|---|---|
| WAPE | 19.1% | 6.0% | |
| share of error that is 13-week level error (same sign within an origin) | **0.96** | 0.79 | +0.43 |
| share of error from spike/dip weeks | 0.04 | 0.00 | +0.23 |
| signed bias (forecast − truth) | −11% (32 of 42 under-forecast) | −2% | −0.36 |
| typical week-to-week change in 2023 | 0.041 | 0.035 | +0.42 |
| level change 2023→2024 | 6.7% | 4.1% | +0.26 |
| non-seasonal steps in `steps.csv` | | | +0.31 |
| 2023 size | 3,404 | 4,127 | −0.13 |
| food places per km², developed-area share | lower | | −0.21, −0.17 |
| border, river, stations, distance to centre | no difference | | ~0 |

- Count-transfer dongs: 6 of 42 hard vs 5 of 382 rest. Event venues (잠실2동, 오륜동, 성산2동, 고척1동): all 4 are hard.
- Below the size floor: 17 of 42 vs 89 of 382.
- Hard dongs are 18.6% of all baseline_v2 absolute error.

So the main trait is not weekly noise: **the hard dongs are wrong about the level for the whole 13 weeks**, mostly too low.
They are dongs whose level moved (steps, transfers, growth such as new housing). Event venues are the exception: there about
60% of the error is spike weeks (an event calendar is the fix, 재현 side).

Classes among the 42: event venue 4, transfer 6, step in `steps.csv` 8, other 24.
Worst examples: 둔촌1동 (59%, reconstruction), 우장산동 (53%), 신수동, 암사1동, 염리동, 상봉1동.

Predicting hard dongs from 2023 only works weakly: a 2023 score (week-to-week change + spike rate − year repeat − size) finds 29% of
the hard 42 in its top 42 (rank corr with WAPE +0.38). The past-origin WAPE rank (0.48 between halves) is a better flag.

## 2. Why: baseline_v2 pulls toward last year's raw level

F = M + w(LY − M). When a dong's level moved during the past year, LY carries the old level, so the forecast is pulled back to it.

## 3. Post-hoc check of a fix (result above already seen; not a selection run)

| WAPE % | all 424 | hard 42 | rest | origins better than v2 |
|---|---|---|---|---|
| v2 (baseline_v2) | 7.40 | 21.85 | 6.43 | |
| anch: M + w(LY − LYM), LYM = last year's 13 weeks before origin | 7.73 | 19.34 | 6.95 | 11/40 |
| mult: M · (LY/LYM)^w | 7.66 | 19.16 | 6.89 | 14/40 |
| M only | 9.37 | 22.10 | 8.51 | 0/40 |
| gate 0.15: mult if the dong's YoY level change differs from Seoul's median by > 0.15, else v2 | 7.35 | 19.28 | 6.55 | 24/40 |
| gate 0.20 | **7.28** | 19.56 | 6.46 | **32/40** |
| gate 0.30 | 7.28 | 20.08 | 6.42 | 33/40 |

- Using last year's shape only (anch, mult) fixes the moved dongs (steps 29.3 → 21.6%) but hurts the stable ones, because for them
  last year's level is real information. Switching per dong, based on a level change visible at the origin, keeps both.
- The gate uses no future data, but the thresholds were tried after seeing these results and the "hard" set is defined by v2 itself
  (the all-424 column is not affected by that). It must be re-run as a pre-committed experiment: threshold chosen walk-forward,
  release lag on, masked and clean truth, bootstrap, against ridge level as well.

## 4. The 42 by cause (added 2026-12-05, `src/review/hard_dongs_trend.py`, `hard_dongs_trend_out.txt`)

| cause | dongs | what goes wrong |
|---|---|---|
| step in `steps.csv` / transfer | 둔촌1 (x3.4 from 2024-10, reconstruction move-in), 우장산 (x0.45 2024-04), 신수 (x0.39 2025-05), 암사1 (x2.1 2025-04), 염리 (x1.95 2025-05), 상봉1, 월계3 (x1.5 2024-11), 개봉3, 월곡1, 장위3, 청운효자, 잠실7, 길음2, 쌍문1 | level pulled back to last year |
| gradual level move, not detected as a step | up: 등촌2 (+88% share by 2025Q3), 화곡8 (+58%), 화곡2, 신월3, 조원, 신당5, 삼양, 돈암1, 가락1, 장위2, 효창, 옥수, 천연, 노량진2; down: 하계2 (−46% from 2024Q4), 화곡4 (−45% 2025Q2), 황학 (−36%), 망우본 (−32%) | same; most hard dongs are under-forecast for this reason |
| event venue | 잠실2, 오륜, 고척1, 성산2 | spike weeks; event calendar |
| summer park / seasonal, different each year | 이촌2, 반포본, 반포2 (Han river parks), 삼청, 신대방2 | 2Q-3Q peaks of changing size |

- Many level moves start in 2024Q4 (2024-10..11), right after the first anomaly window. Some are real (둔촌1 move-in); whether
  others are a data change is not checked.
- 17 of the 42 are below the size floor (out of emerging scoring, still in level).
