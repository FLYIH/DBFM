#!/usr/bin/env bash
# Train the two DBFM branches (they are independent and can run in parallel on different GPUs).
cd "$(dirname "$0")/.." || exit 1

# Low-frequency band (trend)
python train.py --gpu 0 --pth_name DBFM_trend.pth \
    --component trend --sigma_min 0.05

# High-frequency band (periodic)
python train.py --gpu 0 --pth_name DBFM_periodic.pth \
    --component periodic --sigma_min 0.2
