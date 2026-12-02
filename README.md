<div align="center">

# DBFM: Dual-Band Flow Matching for ECG Super-Resolution

**Fan-Yi Hsu**<sup>1,2</sup>, **Kuan-Chen Wang**<sup>2,3</sup>, **I Chiu**<sup>2</sup>, **Kai-Chun Liu**<sup>1</sup>, **Ping-Cheng Yeh**<sup>3</sup>, **Yu Tsao**<sup>2</sup>

<sup>1</sup>National Yang Ming Chiao Tung University, Hsinchu, Taiwan &nbsp;&nbsp; <sup>2</sup>Academia Sinica, Taipei, Taiwan &nbsp;&nbsp; <sup>3</sup>GICE, National Taiwan University, Taipei, Taiwan

[![arXiv](https://img.shields.io/badge/arXiv-2611.32375-b31b1b.svg)](https://arxiv.org/abs/2611.32375)
[![Python](https://img.shields.io/badge/Python-3.9-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2.2-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)

</div>

One-step flow-matching super-resolution for 12-lead ECG. DBFM reconstructs clean
500Hz high-resolution ECG from noisy low-resolution (50Hz) input by splitting the
signal into a low-frequency (trend) and a high-frequency (periodic) band and
learning each band's source-to-target transport with conditional flow matching.

With a single Euler step per band (2 NFE in total), DBFM matches or outperforms
DiSR-ECG on PTB-XL and on zero-shot
Chapman-Shaoxing evaluation, while reducing inference FLOPs by about 98.7%.

## Method

<p align="center">
  <img src="figs/Architecture1.png" width="100%"><br>
  <em>Fig. 1. Overview of the proposed framework.</em>
</p>

**Dual-band decomposition.** A moving average (kernel 51 samples, ~100 ms) splits
both the LR condition and the HR target into a low-frequency (trend) band and a
high-frequency (periodic) band. Each band is reconstructed by its own conditional
flow-matching network, and the two outputs are summed.

<table>
<tr>
<td width="50%" align="center">
  <img src="figs/Architecture2.png" width="100%"><br>
  <em>Fig. 2. One-step inference of CFM for ECG super-resolution.</em>
</td>
<td width="50%">

**Flow matching.** For each band, the flow transports a noisy copy of the LR
condition, `x₀ ~ N(y, σ²I)`, to the HR target along a straight conditional-OT
path (σ = 0.05 for the low band, σ = 0.2 for the high band).

**One-step inference.** A single Euler step per band, so the full model needs only
2 function evaluations.

</td>
</tr>
</table>

**Backbone.** A Mamba-based conditional network shared with DiSR-ECG
([model/denoising_model_small.py](model/denoising_model_small.py)).

## Datasets

| Dataset | Purpose | Config field | Setup |
|---|---|---|---|
| [PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/) | Training / in-domain evaluation | `train.dataset_dir` | Download and point to the extracted folder |
| [MIT-BIH Noise Stress Test Database (NSTDB)](https://www.physionet.org/content/nstdb/1.0.0/) | Noise augmentation (bw/ma/em) | `train.noise_dir` | Download, point to the extracted folder, then copy [info.csv](info.csv) into that same folder (read as `noise_dir/info.csv`) |
| [Chapman-Shaoxing (12-lead ECG arrhythmia database)](https://physionet.org/content/ecg-arrhythmia/1.0.0/) | Cross-dataset zero-shot evaluation | `train.ecg_dataset_dir` | Download and point to the extracted folder |

Data preprocessing is handled in [utils/dataloader.py](utils/dataloader.py):

- Each 12-lead, 10s record at 500Hz is bandpass filtered (Butterworth, 1–45Hz), forming the HR target
- The HR signal is downsampled by a factor of 10 to 50Hz, then linearly interpolated back to 500Hz to form the LR condition
- For PTB-XL, with probability 0.5 a noise segment (bw/em/ma) from NSTDB is injected into the LR signal at a sampled target SNR; Chapman-Shaoxing is evaluated without noise injection
- PTB-XL uses the official folds: 1–8 for training, 9 for validation, 10 for testing

## Environment

Create a dedicated conda env (Python 3.9, CUDA 12.1):

```bash
conda create -n dbfm python=3.9 -y
conda activate dbfm
pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

All package versions are pinned in [requirements.txt](requirements.txt). `mamba-ssm`
compiles CUDA kernels on install, so `torch` must be installed first (as above).
The flow-matching path and ODE solver come from Meta's
[flow_matching](https://github.com/facebookresearch/flow_matching) library.

## Quickstart

### Setup

Edit [config/base.yaml](config/base.yaml) to point to your local data:

| Field | Description |
|---|---|
| `train.dataset_dir` | PTB-XL root |
| `train.noise_dir` | NSTDB root |
| `train.ecg_dataset_dir` | Chapman-Shaoxing root |
| `train.input_*_file` | Index files under `dataset_index/` |

Then generate the dataset index files once:

```bash
python utils/generate_index.py
```

Download the pretrained checkpoints from [Releases](https://github.com/FLYIH/DBFM/releases/tag/v1.0):

```bash
mkdir -p model_pth
wget -O model_pth/DBFM_trend.pth https://github.com/FLYIH/DBFM/releases/download/v1.0/DBFM_trend.pth
wget -O model_pth/DBFM_periodic.pth https://github.com/FLYIH/DBFM/releases/download/v1.0/DBFM_periodic.pth
```

### Training

The two bands are trained independently (they can run in parallel on different GPUs):

```bash
python train.py --gpu 0 --pth_name DBFM_trend.pth    --component trend    --sigma_min 0.05
python train.py --gpu 1 --pth_name DBFM_periodic.pth --component periodic --sigma_min 0.2
```

Checkpoints are saved to `model_pth/`. The default training settings in
`config/base.yaml` (400 epochs, batch size 16, lr 1e-4, L1 velocity loss,
`time_dist: mixture_power` with γ = 2, kernel 51) reproduce the paper.

### Evaluation

```bash
# PTB-XL (in-domain)
python inference.py --gpu 0 --mode ptbxl --save_path ./sr_signal/ptbxl/
python evaluate.py --gt_index ./dataset_index/test.txt --pd_path ./sr_signal/ptbxl/ --out_csv ./DBFM_ptbxl.csv

# Chapman-Shaoxing (zero-shot)
python inference.py --gpu 0 --mode test_ecg --save_path ./sr_signal/chapman/
python evaluate_chapman.py --gt ./dataset_index/ecg_test.txt --pd ./sr_signal/chapman/ --out_csv ./DBFM_chapman.csv
```

`inference.py` defaults to the DBFM setup: it loads `model_pth/DBFM_trend.pth` and
`model_pth/DBFM_periodic.pth`, runs one Euler step per band (`--num_steps 1`,
`--shots 1`) and sums the two outputs. The evaluation scripts report per-sample
MSE / RMSE / SSIM / SNR / PSNR / CoS / MAD.

> Training and evaluation are also wrapped in [scripts/train.sh](scripts/train.sh)
> and [scripts/eval.sh](scripts/eval.sh).

## Results

MSE ×10⁻³, CoS ×10⁻², SNR in dB, MAD ×10⁻¹.

**In-domain (PTB-XL, Fold 10 test set)**

| Method | MSE ↓ | CoS ↑ | SNR ↑ | MAD ↓ |
|---|---|---|---|---|
| LI | 7.477 | 90.211 | 8.592 | 8.773 |
| SRECG | 0.422 | 99.367 | 19.751 | 3.711 |
| DCAE-SR | 4.461 | 97.560 | 12.591 | 9.622 |
| MSECG | 0.184 | 99.745 | 24.037 | 2.206 |
| DiSR-ECG (10 shots) | 0.181 | 99.754 | 24.092 | **2.158** |
| **DBFM (1 shot)** | **0.169** | **99.759** | **24.331** | 2.162 |

**Cross-dataset, zero-shot (Chapman-Shaoxing)**

| Method | MSE ↓ | CoS ↑ | SNR ↑ | MAD ↓ |
|---|---|---|---|---|
| LI | 4.289 | 95.114 | 10.549 | 11.114 |
| SRECG | 1.227 | 98.729 | 17.535 | 6.592 |
| DCAE-SR | 9.017 | 96.168 | 10.829 | 14.099 |
| MSECG | 0.776 | 99.084 | 21.332 | 4.874 |
| DiSR-ECG (10 shots) | 0.642 | **99.376** | 21.939 | 4.469 |
| **DBFM (1 shot)** | **0.631** | 99.335 | **21.960** | **4.375** |

**Computational efficiency**

| Method | Params (M) | NFE ↓ | GFLOPs ↓ | RTF (×10⁻⁴) ↓ |
|---|---|---|---|---|
| SRECG | 3.05 | 1 | 5.88 | 1.30 ± 0.24 |
| DCAE-SR | 28.33 | 1 | 69.75 | 6.99 ± 0.25 |
| MSECG | 1.91 | 1 | 2.01 | 15.00 ± 0.41 |
| DiSR-ECG (10 shots) | 4.58 | 150 | 4958.60 | 4795.47 ± 85.41 |
| DBFM (1 shot) | 9.16 | 2 | 66.11 | 68.87 ± 3.52 |

## Acknowledgements

This work builds upon DiSR-ECG,
[flow_matching](https://github.com/facebookresearch/flow_matching) and
[Mamba](https://github.com/state-spaces/mamba). We thank the authors for
open-sourcing their code. We also thank [PhysioNet](https://physionet.org/) for
providing the PTB-XL, NSTDB, and Chapman-Shaoxing databases.

## Citation

```bibtex
@misc{hsu2026dbfm,
      title={DBFM: Dual-Band Flow Matching for ECG Super-Resolution},
      author={Fan-Yi Hsu and Kuan-Chen Wang and I Chiu and Kai-Chun Liu and Ping-Cheng Yeh and Yu Tsao},
      year={2026},
      eprint={2611.32375},
      archivePrefix={arXiv},
      primaryClass={eess.SP},
      url={https://arxiv.org/abs/2611.32375},
}
```
