"""
Real, computed source -> target distribution panels for ONE specific case (same
record as make_figure_case2.py), in the spirit of the reference figure's
"x0 ~ N(0,1) -> x_t -> x1" panels -- but reasoned from how this model's flow
actually works, not copied blindly:

  - Source X_0 = y0_component + sigma_min * noise: for this ONE fixed case, y0 is
    fixed, so we redraw the random noise N_SAMPLES times to get a REAL empirical
    source distribution (not hand-drawn).
  - Target X_1_hat = single-step (t=0) model output for each of those N_SAMPLES
    source draws. Because the model is near-deterministic (see prior fixed-y0
    experiments), this comes out MUCH narrower than the source -- unlike the
    reference figure's x0/x1, which are drawn with comparable width.
  - The real ground-truth target for this case is also projected onto the same
    axis and marked, for reference against the predicted (narrow) distribution.

Both branches (trend, periodic) use the current best checkpoints: no colored
noise, time_dist=zero (FM_l1_trend_ablation_color_best50.pth /
FM_l1_periodic_ablation_color_best50.pth -- despite the "_color" name, these
were trained WITHOUT --colored_noise; see run.sh).

Each distribution is saved as its own transparent-background PNG (gradient-filled,
same convention as make_distributions.py / make_real_population_ot_diagram.py) so
they can be composed by hand into a single figure alongside the case_panels/
waveform boxes from make_figure_case2.py.

Peak marking: each curve gets a dot at its own KDE mode (the most principled
single "representative point" for that distribution, rather than an arbitrary
draw). The target panel additionally gets the real ground truth marked as a
gold star, since that's the one fixed answer this case's source distribution is
supposed to collapse onto.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import yaml
from scipy.stats import gaussian_kde, skew, kurtosis, shapiro, norm
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Polygon

from model.main_model import FlowMatching, moving_average_decompose
from model.denoising_model_small import ConditionalModel
from utils.dataloader import test_dataset

FM_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECORD = "/data/member1/user_fanyi000/ptbxl/records500/06000/06437_hr"  # same case as make_figure_case2.py (real NSTDB noise, bw, SNR 2.6)
LEAD_IDX = 1
FS = 500
DOWNSAMPLE = 10
TARGET_LEN = 5000
KERNEL_SIZE = 51
N_SAMPLES = 1000
BATCH = 32
SECONDS_TO_SHOW = 0.8  # one beat only, same window as make_figure_case2.py
START_SAMPLE = 375
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "case_dist_panels")
os.makedirs(OUT_DIR, exist_ok=True)

COLOR_SOURCE = "#DEAA87"
COLOR_TARGET = "#558467"

BRANCHES = {
    "trend": dict(sigma_min=0.05, ckpt="FM_l1_trend_ablation_color.pth"),
    "periodic": dict(sigma_min=0.2, ckpt="FM_l1_periodic_ablation_color.pth"),
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_marginal_density(proj, xmin, xmax, color, name, peak_x, gt_x=None, analytic=False):
    # For the source distribution, X_0 = (fixed) y0 + sigma_min * white noise is
    # EXACTLY Gaussian (a linear/PCA projection of a fixed vector + isotropic
    # Gaussian noise is still Gaussian) -- confirmed empirically via skew/kurtosis/
    # Shapiro-Wilk on the 1000 real draws. Plotting the analytic norm.pdf (instead
    # of the empirical KDE) avoids finite-sample KDE tail wiggle that otherwise
    # makes an exactly-symmetric distribution look slightly lopsided once the axis
    # is stripped and the figure is tight-cropped.
    if analytic:
        mu, sd = proj.mean(), proj.std()
        kde = lambda x: norm.pdf(x, mu, sd)
    else:
        kde = gaussian_kde(proj)
    x_grid = np.linspace(xmin, xmax, 500)
    y = kde(x_grid)

    fig, ax = plt.subplots(figsize=(3.4, 1.6))
    ymax = y.max() * 1.25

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

    ax.plot(x_grid, y, color=color, linewidth=2.8)

    peak_y = np.atleast_1d(kde(peak_x))[0]
    ax.scatter([peak_x], [peak_y], s=130, color=color, edgecolor="#999999", linewidth=2.5, zorder=5)

    if gt_x is not None:
        gt_y = np.atleast_1d(kde(gt_x))[0]
        ax.plot([gt_x, gt_x], [0, gt_y], linestyle="--", color="black", linewidth=1.0, zorder=4)
        ax.scatter([gt_x], [gt_y], marker="*", s=180, color="gold", edgecolor="black",
                   linewidth=0.8, zorder=6)

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(0, ymax)
    ax.axis("off")
    fig.patch.set_alpha(0)
    fig.tight_layout(pad=0)
    out_path = os.path.join(OUT_DIR, f"{name}.png")
    fig.savefig(out_path, dpi=200, transparent=True, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"saved {out_path}")


def save_waveform_segment(waveform_ct, color, name):
    """waveform_ct: (C, T) numpy array. Plots LEAD_IDX, first SECONDS_TO_SHOW seconds.
    Styling (figsize, matching-color border, no ticks) mirrors make_figure_case2.py's
    panels exactly, so the two sets of waveform PNGs compose consistently."""
    n_pts = int(SECONDS_TO_SHOW * FS)
    seg = waveform_ct[LEAD_IDX, START_SAMPLE:START_SAMPLE + n_pts]
    fig, ax = plt.subplots(figsize=(4, 2.4))
    ax.plot(seg, linewidth=3, color=color)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(color)
        spine.set_linewidth(3)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.patch.set_alpha(0)
    ax.set_xlim(0, len(seg) - 1)
    fig.tight_layout(pad=0)
    out_path = os.path.join(OUT_DIR, f"{name}.png")
    fig.savefig(out_path, dpi=200, transparent=True, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"saved {out_path}")


# ---- real pipeline: bandpass -> downsample -> add real NSTDB noise -> linear
# interpolate, exactly as used for training/eval (utils.dataloader.test_dataset),
# same case as make_figure_case2.py ----
with open(os.path.join(FM_ROOT, "config/base.yaml")) as f:
    config = yaml.safe_load(f)
train_cfg = config["train"]
ds_case = test_dataset([RECORD], train_cfg, "ptbxl")
cond, hr, _ = ds_case[0]  # cond: (12, 5000) noisy LR interpolated; hr: (12, 5000) clean HR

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

    # Source and predicted-target sit at very different locations along PC1 (PC1
    # is fit on their union, so it mostly just captures the source/target offset,
    # not a meaningful "accuracy" axis) -- a single shared xlim would squash the
    # narrower curve into a corner. Instead, use one SHARED width scale (so
    # narrow-vs-wide stays visually comparable between the two panels) but center
    # each panel on its own distribution.
    scale = max(source_1d.std(), pred_1d.std()) * 3.5
    source_xmin, source_xmax = source_1d.mean() - scale, source_1d.mean() + scale

    # First pass, centered on the mean, just to locate the KDE peak (mode) --
    # the target distribution can be skewed, so its mode isn't exactly its mean.
    pred_kde = gaussian_kde(pred_1d)
    probe_grid = np.linspace(pred_1d.mean() - scale, pred_1d.mean() + scale, 1000)
    pred_peak = probe_grid[np.argmax(pred_kde(probe_grid))]
    # source is plotted as the analytic Gaussian (see save_marginal_density), whose
    # peak is exactly its mean -- no need for an empirical KDE argmax here.
    source_peak = source_1d.mean()

    # Final panel is centered on the peak itself (not the mean), so the marker
    # dot always lands in the middle of the frame regardless of skew. The hump's
    # flanks can still look visually lopsided since the distribution is skewed --
    # that's the real, correctly-scaled shape, not a centering bug.
    target_xmin, target_xmax = pred_peak - scale, pred_peak + scale

    save_marginal_density(source_1d, source_xmin, source_xmax, COLOR_SOURCE,
                           f"source_dist_{branch}", peak_x=source_peak, analytic=True)
    save_marginal_density(pred_1d, target_xmin, target_xmax, COLOR_TARGET, f"target_dist_{branch}",
                           peak_x=pred_peak)

    # the actual real sample (out of the N_SAMPLES draws) whose 1D projection lands
    # closest to each distribution's own KDE peak -- a real waveform, not synthetic
    C, T = y0c.shape[1], y0c.shape[2]
    source_peak_idx = np.argmin(np.abs(source_1d - source_peak))
    pred_peak_idx = np.argmin(np.abs(pred_1d - pred_peak))
    source_peak_waveform = source_samples[source_peak_idx].reshape(C, T)
    pred_peak_waveform = pred_samples[pred_peak_idx].reshape(C, T)

    save_waveform_segment(source_peak_waveform, COLOR_SOURCE, f"waveform_source_peak_{branch}")
    save_waveform_segment(pred_peak_waveform, COLOR_TARGET, f"waveform_target_peak_{branch}")

    sw_stat, sw_p = shapiro(source_1d)
    print(f"[{branch}] source_1d normality check: skew={skew(source_1d):.4f} "
          f"(0=symmetric) kurtosis={kurtosis(source_1d):.4f} (0=Gaussian-like tails) "
          f"Shapiro-Wilk p={sw_p:.4f} (>0.05 => consistent with Gaussian)")

    gt_dist_in_stds = abs(gt_1d - pred_peak) / pred_1d.std()
    print(f"[{branch}] source std={source_1d.std():.4f}  pred std={pred_1d.std():.4f}  "
          f"width ratio (pred/source)={pred_1d.std() / source_1d.std() * 100:.2f}%  "
          f"gt={gt_1d:.4f}  pred_peak={pred_peak:.4f}  "
          f"|gt-pred_peak|={abs(gt_1d - pred_peak):.4f} ({gt_dist_in_stds:.1f} pred-stds -- "
          f"NOTE: this 1D PC1 axis is fit to capture source/target spread, not calibrated "
          f"as an accuracy metric; use RESULTS.md PSNR/MSE for actual accuracy)")

print(f"\nall panels saved to {OUT_DIR}")
