#!/bin/bash
# Resume after the 17:49 server restart: finish variant c (13-week origins), then the reduced ablation.
A="python -m heat_dl.run_common --correction none --target data/processed/mobility/target_2023_2025_s4.csv --out heat_dl/runs/s4_masked --workers 2"
$A --variants c --models gru mlp linear --horizons 13
$A --variants a b --models mlp linear --horizons 13
$A --variants a --models gru --horizons 13
