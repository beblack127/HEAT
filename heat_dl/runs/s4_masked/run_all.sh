#!/bin/bash
# Priority order (compute budget ~2 h on 2 CPUs). Run from the repo root.
set -e
A="python -m heat_dl.run_common --correction none --target data/processed/mobility/target_2023_2025_s4.csv --out heat_dl/runs/s4_masked --workers 2"
$A --variants c --models gru mlp linear --horizons 13          # 1. main variant, 34 origins
$A --variants a b --models mlp linear --horizons 13            # 2. ablation, cheap models
$A --variants c --models gru mlp linear --horizons 4 8 13      # 3. extra origins for 4/8-week horizons
$A --variants a b --models gru --horizons 13                   # 4. ablation, GRU
