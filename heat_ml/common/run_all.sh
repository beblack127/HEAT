#!/bin/sh
# Ridge runs for the selection rule: S4 on the 40 level origins (34 masked origins copied from heat_dl ml_ref),
# and the 34 masked origins under the other three input corrections. 3 shards each, in parallel.
PY=${PY:-python}
cd "$(dirname "$0")/../.."
for k in 0 1 2; do
  $PY -m heat_ml.common.run_ridge --correction s4 --origins pool40 --shard $k/3 --out heat_ml/common/runs/s4 > heat_ml/common/runs/log_s4_$k.txt 2>&1 &
  for c in none legacy daily_jan_did; do
    $PY -m heat_ml.common.run_ridge --correction $c --origins masked13 --shard $k/3 --out heat_ml/common/runs/$c > heat_ml/common/runs/log_${c}_$k.txt 2>&1 &
  done
done
wait
