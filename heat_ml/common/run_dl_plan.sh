#!/bin/sh
# config/dl_plan.yaml runs. Stages 2-3 cover only the judged candidates (dl_xrank, dl_graph), fixed in the plan,
# so every lane can run to the end without looking at scores. 10 lanes; existing files are skipped (resumable).
PY=${PY:-python}
cd "$(dirname "$0")/../.."
LOG=heat_ml/common/runs/models/logs
mkdir -p $LOG
run() { $PY -m heat_ml.common.run_model "$@"; }

judged_lane() {   # model, shard k, shards n: S4 masked13 -> other corrections -> S4 pool40
  m=$1; k=$2; n=$3
  for c in s4 none legacy daily_jan_did; do run --model $m --correction $c --origins masked13 --shard $k/$n; done
  run --model $m --correction s4 --origins pool40 --shard $k/$n
}

for k in 0 1 2 3; do judged_lane dl_xrank $k 4 > $LOG/dl_xrank_$k.txt 2>&1 & done
for k in 0 1 2; do judged_lane dl_graph $k 3 > $LOG/dl_graph_$k.txt 2>&1 & done
run --model dl_xrank_l0 --correction s4 > $LOG/dl_xrank_l0.txt 2>&1 &
run --model dl_graph_placebo --correction s4 > $LOG/dl_graph_placebo.txt 2>&1 &
(for m in dl_gru_c zs_chronos zs_timesfm; do run --model $m --correction s4; done) > $LOG/controls_zero_shot.txt 2>&1 &
wait
