# FM

Flow-matching-based restoration for 12-lead ECG signals. Reconstructs clean
500Hz high-resolution ECG from noisy low-resolution (50Hz) input, using a
conditional rectified-flow (conditional-OT flow matching) model instead of the
original ResShift-style diffusion.


## Data

- [PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/): download and point
  `train.dataset_dir` in `config/base.yaml` to the extracted folder.
- [Chapman-Shaoxing (ecg-arrhythmia)](https://physionet.org/content/ecg-arrhythmia/1.0.0/):
  download and point `train.ecg_dataset_dir` to the extracted folder. Used as
  the `chapman` / `test_ecg` evaluation set.
- [NSTDB](https://www.physionet.org/content/nstdb/1.0.0/): download and point
  `train.noise_dir` to the extracted folder. Then move `info.csv` into that same NSTDB
  folder — read as `noise_dir/info.csv`.

## Config

All paths and hyperparameters live in [config/base.yaml](config/base.yaml):

- `train.dataset_dir` — PTB-XL root
- `train.ecg_dataset_dir` — Chapman-Shaoxing root
- `train.noise_dir` — NSTDB noise root
- `train.pth_path` — default checkpoint path, used by `train.py` (save) and `inference.py` (load) when `--pth_path`/`--pth_name` isn't passed
- `train.input_training_file` / `input_validation_file` / `input_testing_file` / `input_ecg_testing_file` / `input_cpsc_testing_file` / `input_code_testing_file` — index files under `dataset_index/`
- `diffusion.num_steps` — number of Euler ODE steps used when sampling
- `diffusion.sigma_min` — noise scale added to the condition `y0` to form the flow's source distribution `X_0`

**First run:**  `dataset_dir` / `ecg_dataset_dir` point to wherever you put the
data. Set `train.regenerate_index: True` in
`config/base.yaml` once so `train.py` rebuilds `dataset_index/*.txt` from your paths
(you can set it back to `False` afterwards).

## Where to change what

- **Backbone architecture** (the network that predicts velocity from `(x_t, y0, t)`) — [model/denoising_model_small.py](model/denoising_model_small.py)
- **Flow matching algorithm** (path construction, training loss, Euler sampling loop) — [model/main_model.py](model/main_model.py)

## Scripts

Two separate pipelines:

- **[run.sh](run.sh)** — PTB-XL training + inference + evaluation end-to-end:
  ```bash
  python train.py --gpu 2 --pth_name FM.pth
  python inference.py --pth_path ./model_pth/FM.pth --save_path ./sr_signal/ --mode ptbxl --gpu 1
  python evaluate.py --gt_index ./dataset_index/test.txt --pd_path ./sr_signal/ --out_csv ./FM.csv
  ```

- **[chapman.sh](chapman.sh)** — inference on the Chapman-Shaoxing set using an already-trained checkpoint (train on PTB-XL via `run.sh` first), then evaluate:
  ```bash
  python inference.py --pth_path ./model_pth/DiSR-ECG-50.pth --save_path <sr_output_dir> --mode test_ecg --gpu 5
  python evaluate_chapman.py --gt ./dataset_index/ecg_test.txt --pd <sr_output_dir>
  ```
  `chapman.sh` uses `--mode test_ecg` (clean Chapman signals, synthetic degradation).

## Usage

```bash
python train.py --gpu 0 --pth_name FM.pth
# train the flow matching model, saves the best checkpoint to model_pth/

python inference.py --gpu 0 --pth_path ./model_pth/FM.pth --save_path ./sr_signal/ --mode ptbxl --batch_size 1
# run restoration inference, saves outputs to sr_signal/*_sr.npy

python evaluate.py --gt_index ./dataset_index/test.txt --pd_path ./sr_signal/ --out_csv ./FM.csv
# compare sr_signal/ against ground truth, saves metrics to FM.csv
```

All flags are optional and fall back to `config/base.yaml` defaults if omitted.

## Outputs

- `model_pth/*.pth` — trained checkpoint (filename controlled by `train.py --pth_name`)
- `sr_signal/` — reconstructed signals from `inference.py`
- `FM.csv` — per-sample MSE/RMSE/SSIM/SNR/PSNR/COS/MAD from `evaluate.py`
