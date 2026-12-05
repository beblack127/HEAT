#!/usr/bin/env bash
# TFT on one rented GPU (config/jaemin_plan.yaml). Run from a folder holding run_attn.py, static.csv, panel_*.csv.gz
# (data/processed/attn/heat-attn-upload.zip unzipped) and a venv .venv with neuralforecast 3.4.0. The server may be shared:
# CPU threads are capped (THREADS, default 4 per job), jobs run at nice 10, PIDs go to logs/pids.txt (stop by PID only). Six processes share the GPU: S4 seeds 0, 1, 2 and the other three
# corrections with seed 0. Each writes runs/<correction>/tft_seed<k>.csv and skips origins already done.
#   bash run_gpu_server.sh smoke   # two origins, prints the time per fit
#   bash run_gpu_server.sh main    # all six jobs in parallel; returns when all are done, logs in logs/
#   bash run_gpu_server.sh posthoc # post-hoc A (yoy target) and B (yoy + aggregate loss), S4 seeds 0-2 -> runs/s4_A, runs/s4_B
#   bash run_gpu_server.sh smoke_posthoc
# On a shared GPU, take the lock around the whole run:  setsid nohup flock /workspace/.gpu.lock bash run_gpu_server.sh main &
set -e
PY=./.venv/bin/python; TH=${THREADS:-4}
if [ "$1" = smoke_posthoc ]; then
  nice -n 10 $PY run_attn.py --model tft --panel panel_s4.csv.gz --static static.csv --seeds 0 --out smoke_B --device gpu --threads "$TH" --limit 2 --target yoy --loss agg
  exit
fi
if [ "$1" = smoke ]; then
  nice -n 10 $PY run_attn.py --model tft --panel panel_s4.csv.gz --static static.csv --seeds 0 --out smoke --device gpu --threads "$TH" --limit 2
  exit
fi
mkdir -p logs
job() { nice -n 10 $PY run_attn.py --model tft --panel "panel_$1.csv.gz" --static static.csv --seeds "$2" --out "runs/$1" \
          --device gpu --threads "$TH" > "logs/tft_$1_seed$2.log" 2>&1 < /dev/null & echo "$! tft $1 seed$2" >> logs/pids.txt; }
if [ "$1" = posthoc ]; then
  pj() { nice -n 10 $PY run_attn.py --model tft --panel panel_s4.csv.gz --static static.csv --seeds "$2" --out "runs/s4_$1" \
          --device gpu --threads "$TH" --target yoy $3 > "logs/tft_s4_$1_seed$2.log" 2>&1 < /dev/null & echo "$! tft s4_$1 seed$2" >> logs/pids.txt; }
  for k in 0 1 2; do pj A $k ""; pj B $k "--loss agg"; done
else
  job s4 0; job s4 1; job s4 2; job none 0; job legacy 0; job perdong 0
fi
echo "started 6 jobs, $TH CPU threads each"
wait
echo "all jobs done"
