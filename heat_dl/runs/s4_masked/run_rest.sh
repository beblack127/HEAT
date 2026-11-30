#!/bin/bash
# Continues after step 1 of run_all.sh (pid given as $1), with the reduced plan for the ~2 h budget.
while kill -0 "$1" 2>/dev/null; do sleep 20; done
A="python -m heat_dl.run_common --correction none --target data/processed/mobility/target_2023_2025_s4.csv --out heat_dl/runs/s4_masked --workers 2"
$A --variants a b --models mlp linear --horizons 13            # 2. ablation, cheap models
$A --variants a --models gru --horizons 13                     # 4'. GRU, original inputs only
