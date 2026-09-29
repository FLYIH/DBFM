"""
Combined "source -> target" path diagram for one real case, mirroring the
reference figure's x0 -> x_t -> x1 layout, but built from the real distributions
computed in make_case_distributions.py (same case, same checkpoints).

Each branch (trend, periodic) becomes ONE PNG: source bell curve (left, own local
x-scale) -- arrow from its peak -- target bell curve (right, own local x-scale,
with the real ground truth marked as a star). The arrow literally connects the
two KDE peaks (the "representative point" of each distribution), answering
"can I draw a line from the peak" directly.

NOTE: the horizontal gap between the two panels is a fixed layout spacer, not a
real distance -- source and target live in different local coordinate windows
(see make_case_distributions.py's docstring for why a single shared axis
squashes one curve into a corner). Only within-panel shape/width is real.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import yaml
from scipy.stats import gaussian_kde, norm
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Polygon, ConnectionPatch

from model.main_model import FlowMatching, moving_average_decompose
from model.denoising_model_small import ConditionalModel
from utils.dataloader import test_dataset

FM_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECORD = "/data/member1/user_fanyi000/ptbxl/records500/01000/01860_hr"  # same case as make_figure_case2.py (real NSTDB noise, bw, SNR 2.6)
FS = 500
DOWNSAMPLE = 10
TARGET_LEN = 5000
KERNEL_SIZE = 51
N_SAMPLES = 1000
BATCH = 32
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "case_dist_panels")
os.makedirs(OUT_DIR, exist_ok=True)

COLOR_SOURCE = "#DEAA87"
COLOR_TARGET = "#558467"

BRANCHES = {
    "trend": dict(sigma_min=0.05, ckpt="FM_l1_trend_ablation_color.pth"),
    "periodic": dict(sigma_min=0.2, ckpt="FM_l1_periodic_ablation_color.pth"),
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def plot_filled_kde(ax, proj, xmin, xmax, color, peak_x, gt_x=None, analytic=False):
    # source is exactly Gaussian (fixed y0 + isotropic noise, linearly projected) --
    # plot the analytic norm.pdf instead of the empirical KDE so it doesn't pick up
    # finite-sample tail wiggle (see make_case_distributions.py for the full story).
    if analytic:
        mu, sd = proj.mean(), proj.std()
        kde = lambda x: norm.pdf(x, mu, sd)
    else:
        kde = gaussian_kde(proj)
    x_grid = np.linspace(xmin, xmax, 500)
    y = kde(x_grid)
    ymax = y.max() * 1.35

    rgb = to_rgb(color)
    gradient = np.zeros((256, 1, 4))
    gradient[:, 0, 0] = rgb[0]
    gradient[:, 0, 1] = rgb[1]
    gradient[:, 0, 2] = rgb[2]
    gradient[:, 0, 3] = np.linspace(0.4, 0.98, 256)
    im = ax.imshow(gradient, extent=[xmin, xmax, 0, ymax], origin="lower", aspect="auto")

    verts = list(zip(x_grid, y)) + [(x_grid[-1], 0), (x_grid[0], 0)]
    clip_poly = Polygon(verts, closed=True, facecolor="none", edgecolor="none", transform=ax.transData)
    ax.add_patch(clip_poly)
    im.set_clip_path(clip_poly)

    ax.plot(x_grid, y, color=color, linewidth=1.8)

    peak_y = np.atleast_1d(kde(peak_x))[0]
    ax.scatter([peak_x], [peak_y], s=160, color=color, edgecolor="#999999", linewidth=1.8, zorder=5)

    if gt_x is not None:
        gt_y = np.atleast_1d(kde(gt_x))[0]
        ax.plot([gt_x, gt_x], [0, gt_y], linestyle="--", color="black", linewidth=1.0, zorder=4)
        ax.scatter([gt_x], [gt_y], marker="*", s=220, color="gold", edgecolor="black",
                   linewidth=0.9, zorder=6)

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(0, ymax)
    ax.axis("off")
    return peak_y


# ---- real pipeline: bandpass -> downsample -> add real NSTDB noise -> linear
# interpolate, exactly as used for training/eval (utils.dataloader.test_dataset),
# same case as make_figure_case2.py / make_case_distributions.py ----
with open(os.path.join(FM_ROOT, "config/base.yaml")) as f:
    config = yaml.safe_load(f)
train_cfg = config["train"]
ds_case = test_dataset([RECORD], train_cfg, "ptbxl")
cond, hr, _ = ds_case[0]

hr_t = hr.unsqueeze(0).to(device)
lr_t = cond.unsqueeze(0).to(device)

trend_hr = moving_average_decompose(hr_t, KERNEL_SIZE)
periodic_hr = hr_t - trend_hr
trend_lr = moving_average_decompose(lr_t, KERNEL_SIZE)
periodic_lr = lr_t - trend_lr

y0_by_branch = {"trend": trend_lr, "periodic": periodic_lr}
gt_by_branch = {"trend": trend_hr, "periodic": periodic_hr}

for branch, cfg in BRANCHES.items():
    sigma_min = cfg["sigma_min"]
    y0c = y0_by_branch[branch]
    gt = gt_by_branch[branch]

    diff_cfg = {"num_steps": 1, "sigma_min": sigma_min, "component": branch,
                "component_kernel_size": KERNEL_SIZE, "colored_noise": False}
    model = FlowMatching(ConditionalModel(80).to(device), {"diffusion": diff_cfg}, device)
    model.load_state_dict(torch.load(os.path.join(FM_ROOT, "model_pth", cfg["ckpt"]), map_location=device))
    model.to(device).eval()

    torch.manual_seed(0)
    source_samples, pred_samples = [], []
    with torch.no_grad():
        remaining = N_SAMPLES
        while remaining > 0:
            b = min(BATCH, remaining)
            y0_batch = y0c.repeat(b, 1, 1)
            noise = torch.randn_like(y0_batch)
            x_init = y0_batch + sigma_min * noise
            t = torch.zeros(b, device=device)
            v_pred = model.model(x_init, y0_batch, t)
            x1 = x_init + v_pred
            source_samples.append(x_init.flatten(1).cpu().numpy())
            pred_samples.append(x1.flatten(1).cpu().numpy())
            remaining -= b
    source_samples = np.concatenate(source_samples, axis=0)
    pred_samples = np.concatenate(pred_samples, axis=0)
    gt_flat = gt.flatten(1).cpu().numpy()

    pca = PCA(n_components=1)
    pca.fit(np.concatenate([source_samples, pred_samples], axis=0))
    source_1d = pca.transform(source_samples)[:, 0]
    pred_1d = pca.transform(pred_samples)[:, 0]
    gt_1d = pca.transform(gt_flat)[0, 0]

    scale = max(source_1d.std(), pred_1d.std()) * 3.5
    source_xmin, source_xmax = source_1d.mean() - scale, source_1d.mean() + scale
    target_xmin, target_xmax = pred_1d.mean() - scale, pred_1d.mean() + scale

    grid_t = np.linspace(target_xmin, target_xmax, 1000)
    # source is plotted as the analytic Gaussian -- its peak is exactly its mean.
    source_peak = source_1d.mean()
    pred_peak = grid_t[np.argmax(gaussian_kde(pred_1d)(grid_t))]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(8, 3))
    peak_y0 = plot_filled_kde(ax0, source_1d, source_xmin, source_xmax, COLOR_SOURCE, source_peak, analytic=True)
    peak_y1 = plot_filled_kde(ax1, pred_1d, target_xmin, target_xmax, COLOR_TARGET, pred_peak)

    con = ConnectionPatch(
        xyA=(source_peak, peak_y0), coordsA="data", axesA=ax0,
        xyB=(pred_peak, peak_y1), coordsB="data", axesB=ax1,
        arrowstyle="-|>", mutation_scale=18, linewidth=2.0, color="#555555", zorder=10,
    )
    fig.add_artist(con)

    ax0.text(0.5, -0.08, "t = 0 (source)", transform=ax0.transAxes, ha="center", fontsize=10)
    ax1.text(0.5, -0.08, "t = 1 (target)", transform=ax1.transAxes, ha="center", fontsize=10)
    fig.suptitle(f"{branch} branch -- real case path (peak-to-peak)", fontsize=11, y=1.02)

    fig.patch.set_alpha(0)
    fig.tight_layout()
    out_path = os.path.join(OUT_DIR, f"case_path_{branch}.png")
    fig.savefig(out_path, dpi=170, transparent=True, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_path}")
