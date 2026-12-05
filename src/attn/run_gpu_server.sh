#!/usr/bin/env bash
# TFT on one rented GPU (config/jaemin_plan.yaml). Run from a folder holding run_attn.py, static.csv, panel_*.csv.gz
# (data/processed/attn/heat-attn-upload.zip unzipped). Six processes share the GPU: S4 seeds 0, 1, 2 and the other three
# corrections with seed 0. Each writes runs/<correction>/tft_seed<k>.csv and skips origins already done.
#   bash run_gpu_server.sh smoke   # two origins, prints the time per fit
#   bash run_gpu_server.sh main    # all six jobs in the background, logs in logs/
set -e
NP=$(nproc); TH=$(( NP / 6 > 1 ? NP / 6 : 1 ))
if [ "$1" = smoke ]; then
  python run_attn.py --model tft --panel panel_s4.csv.gz --static static.csv --seeds 0 --out smoke --device gpu --threads "$NP" --limit 2
  exit
fi
mkdir -p logs
job() { setsid nohup python run_attn.py --model tft --panel "panel_$1.csv.gz" --static static.csv --seeds "$2" --out "runs/$1" \
          --device gpu --threads "$TH" > "logs/tft_$1_seed$2.log" 2>&1 < /dev/null & }
job s4 0; job s4 1; job s4 2; job none 0; job legacy 0; job perdong 0
echo "started 6 jobs, $TH CPU threads each"
