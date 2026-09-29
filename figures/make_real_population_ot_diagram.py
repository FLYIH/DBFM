"""
Real, computed version of the MOTFM-style diagram (population-level source/target
contours + one specific example's real sampling path overlaid).

Unlike make_path_diagram.py (illustrative/schematic), everything here is computed
from real PTB-XL test data and the actual trained checkpoints:
  - Source contour  = real X_0 = y0_periodic + sigma*colored_noise, aggregated over
                       many real test examples (population-level, NOT a clean Gaussian
                       -- our source is conditional on y0, unlike a standard
                       unconditional N(0,I) prior, see conversation notes).
  - Target contour   = real periodic ground-truth component, aggregated over the same
                       examples (population-level real data manifold).
  - Overlaid path    = ONE specific real test example's actual sampling trajectory:
                       multi-step (16-step, uniform-t checkpoint) and single-step
                       (t=0 checkpoint), both real model rollouts, not schematic.
Both the population contours and the single-example path are projected into the SAME
shared 2D PCA space (fit on the population target samples) so they are directly
comparable on one plot, exactly mirroring the reference figure's structure.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from sklearn.decomposition import PCA
import yaml

from model.main_model import FlowMatching, moving_average_decompose, colored_noise
from model.denoising_model_small import ConditionalModel
from utils.dataloader import test_dataset, get_dataset_filelist

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dist_panels")
os.makedirs(OUT_DIR, exist_ok=True)

COLOR_SOURCE = "#DEAA87"
COLOR_TARGET = "#558467"
COLOR_MULTI = "#558467"
COLOR_SINGLE = "#558467"

KERNEL_SIZE = 51
SIGMA_PERIODIC = 0.2
COMPONENT = "periodic"
N_POPULATION = 300
MULTISTEP_STEPS = 16

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config/base.yaml")) as f:
    config = yaml.safe_load(f)
train_cfg = config["train"]
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # dataloader paths are relative to FM/

test_indexes = get_dataset_filelist(train_cfg, mode="ptbxl")
ds_pop = test_dataset(test_indexes[:N_POPULATION], train_cfg, "ptbxl")
loader = torch.utils.data.DataLoader(ds_pop, batch_size=32, shuffle=False, num_workers=4)

diff_cfg_single = {"num_steps": 1, "sigma_min": SIGMA_PERIODIC, "component": COMPONENT,
                    "component_kernel_size": KERNEL_SIZE, "colored_noise": True}
model_single = FlowMatching(ConditionalModel(80).to(device), {"diffusion": diff_cfg_single}, device)
model_single.load_state_dict(torch.load("./model_pth/FM_l1_periodic_t_zero.pth", map_location=device))
model_single.to(device).eval()

diff_cfg_multi = {"num_steps": MULTISTEP_STEPS, "sigma_min": SIGMA_PERIODIC, "component": COMPONENT,
                   "component_kernel_size": KERNEL_SIZE, "colored_noise": True}
model_multi = FlowMatching(ConditionalModel(80).to(device), {"diffusion": diff_cfg_multi}, device)
model_multi.load_state_dict(torch.load("./model_pth/FM_l1_periodic_colored.pth", map_location=device))
model_multi.to(device).eval()

# ---- 1. population-level source/target samples (real, aggregated over N examples) ----
print(f"computing population source/target over {N_POPULATION} real test examples...")
target_samples, source_samples = [], []
with torch.no_grad():
    for cond, hr, names in loader:
        cond, hr = cond.to(device), hr.to(device)
        periodic_gt = hr - moving_average_decompose(hr, KERNEL_SIZE)
        periodic_lr = cond - moving_average_decompose(cond, KERNEL_SIZE)
        noise = colored_noise(periodic_lr, KERNEL_SIZE, "high")
        x0_source = periodic_lr + SIGMA_PERIODIC * noise

        target_samples.append(periodic_gt.flatten(1).cpu().numpy())
        source_samples.append(x0_source.flatten(1).cpu().numpy())

target_samples = np.concatenate(target_samples, axis=0)
source_samples = np.concatenate(source_samples, axis=0)

# shared 2D PCA, fit on the population TARGET (real data manifold), matching
# make_real_distributions.py's convention
pca = PCA(n_components=2)
pca.fit(target_samples)
print(f"2D PCA explained variance ratio: {pca.explained_variance_ratio_}, "
      f"total={pca.explained_variance_ratio_.sum()*100:.2f}%")

target_2d = pca.transform(target_samples)
source_2d = pca.transform(source_samples)

# ---- 2. ONE specific real example's real sampling path (multi-step + single-step) ----
ds_one = test_dataset(test_indexes[:1], train_cfg, "ptbxl")
cond1, hr1, name1 = ds_one[0]
y0 = cond1.unsqueeze(0).to(device)
x0 = hr1.unsqueeze(0).to(device)

torch.manual_seed(1)
y0_periodic = model_single._apply_component(y0)
shared_noise = colored_noise(y0_periodic, KERNEL_SIZE, "high")

@torch.no_grad()
def collect_multistep_traj(fm_model, y0c, noise):
    x_init = y0c + fm_model.sigma_min * noise
    ts = torch.linspace(0.0, 1.0, fm_model.num_steps + 1, device=device)
    traj = [x_init.clone()]
    x_t = x_init
    for i in range(fm_model.num_steps):
        t_cur = ts[i].expand(1)
        v_pred = fm_model.model(x_t, y0c, t_cur)
        dt = (ts[i + 1] - ts[i]).item()
        x_t = x_t + v_pred * dt
        traj.append(x_t.clone())
    return traj

@torch.no_grad()
def collect_singlestep_traj(fm_model, y0c, noise):
    x_init = y0c + fm_model.sigma_min * noise
    v_pred = fm_model.model(x_init, y0c, torch.zeros(1, device=device))
    return [x_init.clone(), (x_init + v_pred).clone()]

traj_multi = collect_multistep_traj(model_multi, y0_periodic, shared_noise)
traj_single = collect_singlestep_traj(model_single, y0_periodic, shared_noise)
periodic_gt_this = x0 - moving_average_decompose(x0, KERNEL_SIZE)

traj_multi_2d = np.stack([pca.transform(t.flatten(1).cpu().numpy())[0] for t in traj_multi])
traj_single_2d = np.stack([pca.transform(t.flatten(1).cpu().numpy())[0] for t in traj_single])
gt_2d = pca.transform(periodic_gt_this.flatten(1).cpu().numpy())[0]

print(f"multi-step path (2D): start={traj_multi_2d[0]}, end={traj_multi_2d[-1]}")
print(f"single-step path (2D): start={traj_single_2d[0]}, end={traj_single_2d[-1]}")
print(f"real ground truth (2D): {gt_2d}")

# ---- 3. plot: real 2D KDE contours (population) + real single-example path overlaid ----
all_2d = np.concatenate([source_2d, target_2d], axis=0)
xmin, xmax = np.percentile(all_2d[:, 0], 0.5), np.percentile(all_2d[:, 0], 99.5)
ymin, ymax = np.percentile(all_2d[:, 1], 0.5), np.percentile(all_2d[:, 1], 99.5)
xpad, ypad = (xmax - xmin) * 0.15, (ymax - ymin) * 0.15
xmin, xmax, ymin, ymax = xmin - xpad, xmax + xpad, ymin - ypad, ymax + ypad

xx, yy = np.mgrid[xmin:xmax:150j, ymin:ymax:150j]
grid_points = np.vstack([xx.ravel(), yy.ravel()])

def clipped(points_2d):
    mask = ((points_2d[:, 0] >= xmin) & (points_2d[:, 0] <= xmax) &
            (points_2d[:, 1] >= ymin) & (points_2d[:, 1] <= ymax))
    return points_2d[mask]

source_kde = gaussian_kde(clipped(source_2d).T)
target_kde = gaussian_kde(clipped(target_2d).T)
zz_source = np.reshape(source_kde(grid_points), xx.shape)
zz_target = np.reshape(target_kde(grid_points), xx.shape)

fig, ax = plt.subplots(figsize=(9, 7))
ax.contour(xx, yy, zz_source, levels=6, colors=COLOR_SOURCE, linewidths=1.2)
ax.contourf(xx, yy, zz_source, levels=6, colors=[COLOR_SOURCE] * 6, alpha=0.10)
ax.contour(xx, yy, zz_target, levels=6, colors=COLOR_TARGET, linewidths=1.2)
ax.contourf(xx, yy, zz_target, levels=6, colors=[COLOR_TARGET] * 6, alpha=0.10)

ax.plot(traj_multi_2d[:, 0], traj_multi_2d[:, 1], "o-", color=COLOR_MULTI, markersize=5,
        linewidth=1.6, label=f"Multi-step path ({MULTISTEP_STEPS} steps, real)", zorder=5)
ax.plot(traj_single_2d[:, 0], traj_single_2d[:, 1], "o-", color=COLOR_SINGLE, markersize=8,
        linewidth=2.8, label="Single-step (t=0) direct jump, real", zorder=6)
ax.scatter(*gt_2d, marker="*", s=260, color="gold", edgecolor="black", linewidth=0.8,
           zorder=7, label="Real ground truth (this example)")

# source/target overlap heavily (unlike the illustrative reference figure) since they
# share the same underlying inter-patient variation -- offset labels to opposite
# corners of the shared blob instead of the (coincident) centers, to avoid overlap
# with each other, the star, and the path
ax.text(xmin + (xmax - xmin) * 0.08, ymin + (ymax - ymin) * 0.10, "X$_0$ (Source)\n[population, real]",
        ha="left", fontsize=10, fontweight="bold", color=COLOR_SOURCE)
ax.text(xmax - (xmax - xmin) * 0.08, ymax - (ymax - ymin) * 0.10, "X$_1$ (Target)\n[population, real]",
        ha="right", fontsize=10, fontweight="bold", color=COLOR_TARGET)

ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
ax.set_title(f"Real population-level source/target (n={N_POPULATION} test examples)\n"
             "+ one real example's sampling path overlaid", fontsize=11)
ax.legend(fontsize=8, loc="best")
fig.tight_layout()
out_path = os.path.join(OUT_DIR, "real_population_ot_diagram.png")
fig.savefig(out_path, dpi=170)
print(f"\nsaved {out_path}")

# ---- 4. standalone 1D marginal distributions (PC1), reusing this exact same 2D
#    PCA fit/data -- individual, transparent-background panels, same convention as
#    make_real_distributions.py's source_real_periodic.png / target_real_periodic.png
def save_marginal_density(proj, color, name):
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Polygon

    proj_bulk = proj[(proj >= xmin) & (proj <= xmax)]
    kde = gaussian_kde(proj_bulk)
    x_grid = np.linspace(xmin, xmax, 500)
    y = kde(x_grid)

    fig_d, ax_d = plt.subplots(figsize=(3.4, 2.2))
    ymax_d = y.max() * 1.15

    # same vertical-gradient fill convention as make_distributions.py: transparent
    # near the baseline, solid color near the peak, clipped to the area under the curve
    rgb = to_rgb(color)
    gradient = np.zeros((256, 1, 4))
    gradient[:, 0, 0] = rgb[0]
    gradient[:, 0, 1] = rgb[1]
    gradient[:, 0, 2] = rgb[2]
    gradient[:, 0, 3] = np.linspace(0.4, 0.98, 256)
    im = ax_d.imshow(gradient, extent=[xmin, xmax, 0, ymax_d], origin="lower", aspect="auto")

    verts = list(zip(x_grid, y)) + [(x_grid[-1], 0), (x_grid[0], 0)]
    clip_poly = Polygon(verts, closed=True, facecolor="none", edgecolor="none", transform=ax_d.transData)
    ax_d.add_patch(clip_poly)
    im.set_clip_path(clip_poly)

    ax_d.plot(x_grid, y, color=color, linewidth=1.8)
    ax_d.set_xlim(xmin, xmax)
    ax_d.set_ylim(0, ymax_d)
    ax_d.axis("off")
    fig_d.patch.set_alpha(0)
    fig_d.tight_layout(pad=0)
    out_path_d = os.path.join(OUT_DIR, f"{name}.png")
    fig_d.savefig(out_path_d, dpi=200, transparent=True, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig_d)
    print(f"saved {out_path_d}")

save_marginal_density(source_2d[:, 0], COLOR_SOURCE, "source_pc1_marginal")
save_marginal_density(target_2d[:, 0], COLOR_TARGET, "target_pc1_marginal")
