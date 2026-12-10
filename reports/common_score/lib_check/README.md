# Common scorer as a function library (2026-12-10)

`src/common_score/scoring.py` (`Scorer`) holds the agreed scoring; `score_common.py` is now a thin runner over it.

- `Scorer(jc, peaks, source)`: loads the S4 panel, masks, lag history and the dong exclusions (transfer, 2025-09 source step, steps, unexplained spike days).
- `load_dir(path, col=None)`: per-origin forecast files in the common format (last column by default) -> `{origin: 13 x 424}`.
- `score_emerging(cands, mode, types=None)`: P@10 on clean / no-steps / no-spikes / old sets, Spearman; blend added.
- `score_level(cands, mode, types=None)`: e13 median, share <= 10%, weekly WAPE, confidence tiers; baseline_v2 and gate x=0.40 added.
- `judge(...)`: the agreed replacement rule. `by_type_table(em, lv)`: pooled per-type report.
- `types`: unit -> type mapping, or a table with unit, type and optional origin (재현 `cause_types_by_origin.csv` after renaming `ctype` to `type`).
  Emerging per type: how many of the Seoul-wide true / predicted top 10% fall in the type, hits, Spearman inside the type. Level per type: e13 median, share <= 10%, weekly WAPE.

Checks (fill_lastyear, team dong sets):
- `score_common.py` rerun through the library: `emerging_by_origin.csv`, `level_by_origin.csv`, `summary.json` are byte-identical to commit 48a513b.
- `check_scoring.py` (`check_out.txt`): P@10 ridge 0.5423, blend 0.5165, e13 baseline_v2 0.0505; type rows add up to the Seoul-wide rows (top-10% counts, hits / true_top = P@10, dong counts). All OK.

The per-type numbers in `check_out.txt` only test the code; type-by-model judgement is 재현's experiment 4.
