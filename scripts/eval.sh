#!/usr/bin/env bash
# One-step DBFM inference + evaluation on PTB-XL (in-domain) and Chapman-Shaoxing (zero-shot).
cd "$(dirname "$0")/.." || exit 1

# PTB-XL test fold
python inference.py --gpu 0 --mode ptbxl --save_path ./sr_signal/ptbxl/
python evaluate.py --gt_index ./dataset_index/test.txt --pd_path ./sr_signal/ptbxl/ --out_csv ./DBFM_ptbxl.csv

# Chapman-Shaoxing (zero-shot)
python inference.py --gpu 0 --mode test_ecg --save_path ./sr_signal/chapman/
python evaluate_chapman.py --gt ./dataset_index/ecg_test.txt --pd ./sr_signal/chapman/ --out_csv ./DBFM_chapman.csv
