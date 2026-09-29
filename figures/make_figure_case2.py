import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
import os
import random
import yaml

# make ../model importable regardless of which directory this script is run from
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.main_model import moving_average_decompose, FlowMatching
from model.denoising_model_small import ConditionalModel
from utils.dataloader import test_dataset
import torch

FM_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(FM_ROOT)  # dataloader paths in config/base.yaml are relative to FM/
RECORD = "/data/member1/user_fanyi000/ptbxl/records500/06000/06437_hr"  # real NSTDB noise (bw, SNR 0.0 -- much heavier than case1's 2.6) -- rescanned across 1123 noisy PTB-XL test records for max LR-vs-HR contrast + tight SR-vs-HR match; record is otherwise a normal sinus-rhythm ECG (ptbxl_database.csv scp_codes: NORM), so the huge LR distortion here is purely the injected baseline-wander noise, not pathology
FID = 6437  # ecg_id, used only to seed the noise-segment draw below for reproducibility
random.seed(FID)  # utils.dataloader.test_dataset draws its noise segment via the same global `random` module (rd.randint) and is otherwise unseeded -- fix it here so reruns pick the same segment
LEAD_IDX = 9  # V4
FS = 500
DOWNSAMPLE = 10
TARGET_LEN = 5000
KERNEL_SIZE = 51
SIGMA_TREND = 0.05
SIGMA_PERIODIC = 0.2
SECONDS_TO_SHOW = 0.8  # one beat only (R-R interval here is ~0.60s; window sits between the neighboring beats)
START_SAMPLE = 375  # display window chosen for max LR-vs-HR contrast + tight SR-vs-HR match
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "case_panels")
os.makedirs(OUT_DIR, exist_ok=True)

# current best checkpoints: no colored noise, time_dist=zero (see run.sh "ablation color")
TREND_CKPT = "FM_l1_trend_ablation_color.pth"
PERIODIC_CKPT = "FM_l1_periodic_ablation_color.pth"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

COLOR_GT = "#876CB5"       # purple
COLOR_TREND = "#567099"    # blue
COLOR_PERIODIC = "#D4625D" # red
COLOR_LR = "#000000"       # black

def decompose(sig_np):
    t = torch.from_numpy(sig_np.T[None]).float()
    trend = moving_average_decompose(t, KERNEL_SIZE)
    periodic = t - trend
    return trend[0].numpy().T, periodic[0].numpy().T

# ---- real pipeline: bandpass -> downsample -> add real NSTDB noise -> linear
# interpolate, exactly as used for training/eval (utils.dataloader.test_dataset) ----
with open("config/base.yaml") as f:
    config = yaml.safe_load(f)
train_cfg = config["train"]
ds = test_dataset([RECORD], train_cfg, "ptbxl")
cond, hr, _ = ds[0]  # cond: (12, 5000) noisy LR interpolated; hr: (12, 5000) clean HR

lr_signal = cond.numpy().T   # (5000, 12), matches previous lr_signal convention
hr_signal = hr.numpy().T     # (5000, 12), matches previous hr_signal convention

trend_hr, periodic_hr = decompose(hr_signal)
trend_lr, periodic_lr = decompose(lr_signal)

torch.manual_seed(0)
t_shape = torch.from_numpy(lr_signal.T[None]).float()
trend_white = torch.randn_like(t_shape)
trend_noise_raw = (trend_white / trend_white.std())[0].numpy().T
periodic_white = torch.randn_like(t_shape)
periodic_noise_raw = (periodic_white / periodic_white.std())[0].numpy().T
trend_noise = trend_noise_raw * SIGMA_TREND
periodic_noise = periodic_noise_raw * SIGMA_PERIODIC

# X_0 source distribution per branch: y0_component + sigma * noise
trend_plus_noise = trend_lr + trend_noise
periodic_plus_noise = periodic_lr + periodic_noise

# ---- real single-step (t=0) SR output per branch, same pipeline as inference.py:
# the FULL lr_signal (not pre-decomposed) is fed in, and the model's own
# _apply_component extracts trend/periodic internally -- exactly mirroring how
# inference.py calls model.denoising(cond_batch) for each branch.
lr_full_t = torch.from_numpy(lr_signal.T[None]).float().to(device)

diff_cfg_trend = {"num_steps": 1, "sigma_min": SIGMA_TREND, "component": "trend",
                   "component_kernel_size": KERNEL_SIZE, "colored_noise": False}
model_trend = FlowMatching(ConditionalModel(80).to(device), {"diffusion": diff_cfg_trend}, device)
model_trend.load_state_dict(torch.load(os.path.join(FM_ROOT, "model_pth", TREND_CKPT), map_location=device))
model_trend.to(device).eval()

diff_cfg_periodic = {"num_steps": 1, "sigma_min": SIGMA_PERIODIC, "component": "periodic",
                      "component_kernel_size": KERNEL_SIZE, "colored_noise": False}
model_periodic = FlowMatching(ConditionalModel(80).to(device), {"diffusion": diff_cfg_periodic}, device)
model_periodic.load_state_dict(torch.load(os.path.join(FM_ROOT, "model_pth", PERIODIC_CKPT), map_location=device))
model_periodic.to(device).eval()

torch.manual_seed(0)
with torch.no_grad():
    trend_sr_t = model_trend.sample(lr_full_t)
    periodic_sr_t = model_periodic.sample(lr_full_t)
combined_sr_t = trend_sr_t + periodic_sr_t

trend_sr = trend_sr_t[0].cpu().numpy().T
periodic_sr = periodic_sr_t[0].cpu().numpy().T
combined_sr = combined_sr_t[0].cpu().numpy().T

n_pts = int(SECONDS_TO_SHOW * FS)
s, e = START_SAMPLE, START_SAMPLE + n_pts
t_rel = np.arange(n_pts) / FS  # shared time axis (seconds), identical for every panel below -- hidden (no ticks) but enforced so all panels line up when composited

panels = [
    ("lr", lr_signal[s:e, LEAD_IDX], COLOR_LR),
    ("hr_gt", hr_signal[s:e, LEAD_IDX], COLOR_GT),
    ("trend_lr", trend_lr[s:e, LEAD_IDX], COLOR_TREND),
    ("periodic_lr", periodic_lr[s:e, LEAD_IDX], COLOR_PERIODIC),
    ("trend_noise", trend_noise[s:e, LEAD_IDX], COLOR_TREND),
    ("periodic_noise", periodic_noise[s:e, LEAD_IDX], COLOR_PERIODIC),
    ("trend_plus_noise", trend_plus_noise[s:e, LEAD_IDX], COLOR_TREND),
    ("periodic_plus_noise", periodic_plus_noise[s:e, LEAD_IDX], COLOR_PERIODIC),
    ("trend_gt", trend_hr[s:e, LEAD_IDX], COLOR_TREND),
    ("periodic_gt", periodic_hr[s:e, LEAD_IDX], COLOR_PERIODIC),
    ("trend_sr", trend_sr[s:e, LEAD_IDX], COLOR_TREND),
    ("periodic_sr", periodic_sr[s:e, LEAD_IDX], COLOR_PERIODIC),
    ("combined_sr", combined_sr[s:e, LEAD_IDX], COLOR_GT),
]

# shared y-axis range across ALL panels -- no per-panel autoscale, so true relative
# amplitude (e.g. how far lr's baseline wander sits from hr_gt/combined_sr) is preserved
# instead of every panel being independently stretched to fill its own box. Axis is not drawn either way.
y_all = np.concatenate([sig_ for _, sig_, _ in panels])
y_pad = 0.05 * (y_all.max() - y_all.min())
Y_LO, Y_HI = y_all.min() - y_pad, y_all.max() + y_pad

for name, sig_, color in panels:
    assert len(sig_) == n_pts, f"{name}: panel length {len(sig_)} != shared window {n_pts}"
    fig, ax = plt.subplots(figsize=(4, 2.4))
    ax.plot(t_rel, sig_, linewidth=3.5, color=color)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(color)
        spine.set_linewidth(3.5)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.patch.set_alpha(0)
    ax.set_xlim(t_rel[0], t_rel[-1])  # same shared time axis for every panel (not drawn -- ticks stay hidden above)
    ax.set_ylim(Y_LO, Y_HI)           # same shared amplitude axis for every panel (not drawn -- no autoscale)
    fig.tight_layout(pad=0)
    out_path = os.path.join(OUT_DIR, f"{name}.png")
    fig.savefig(out_path, dpi=200, transparent=True, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"saved {out_path}")
