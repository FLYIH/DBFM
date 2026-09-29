import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

OUT_DIR = "./dist_panels"
os.makedirs(OUT_DIR, exist_ok=True)

COLOR_SOURCE = "#DEAA87"
COLOR_TARGET = "#558467"
COLOR_SR_SINGLE = "#558467"   # red -- our single-step (t=0) deterministic output
COLOR_SR_MULTI = "#558467"    # muted maroon -- multi-step (uniform-t) output, distinct from single-step


x = np.linspace(-4, 4, 800)

def gaussian(x, mu, sigma):
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2)

def save_density(y, color, name, xlim=(-4, 4)):
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Polygon

    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    ymax = max(y) * 1.15

    # vertical gradient fill: transparent near the baseline (y=0), solid color near
    # the curve's peak -- clipped to the area under the density curve
    rgb = to_rgb(color)
    gradient = np.zeros((256, 1, 4))
    gradient[:, 0, 0] = rgb[0]
    gradient[:, 0, 1] = rgb[1]
    gradient[:, 0, 2] = rgb[2]
    gradient[:, 0, 3] = np.linspace(0.4, 0.98, 256)
    im = ax.imshow(gradient, extent=[xlim[0], xlim[1], 0, ymax], origin="lower", aspect="auto")

    verts = list(zip(x, y)) + [(x[-1], 0), (x[0], 0)]
    clip_poly = Polygon(verts, closed=True, facecolor="none", edgecolor="none", transform=ax.transData)
    ax.add_patch(clip_poly)
    im.set_clip_path(clip_poly)

    ax.plot(x, y, color=color, linewidth=1.8)
    ax.set_xlim(*xlim)
    ax.set_ylim(0, max(y) * 1.15)
    ax.axis("off")
    fig.patch.set_alpha(0)
    fig.tight_layout(pad=0)
    out_path = os.path.join(OUT_DIR, f"{name}.png")
    fig.savefig(out_path, dpi=200, transparent=True, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"saved {out_path}")

# 1. Source / prior / LR: a single, symmetric Gaussian bump (X_0 = y0 + sigma*noise)
y_source = gaussian(x, mu=0, sigma=1.0)
save_density(y_source, COLOR_SOURCE, "source_gaussian")

# 2. Target (real data, x1): shape informed by the REAL PCA+KDE measurement on
#    actual periodic-component training data (target_real_periodic.png) -- a single
#    dominant, fairly sharp peak (not a plain symmetric Gaussian) with a small left
#    shoulder and a broader, lower right tail (mild right-skew), not the arbitrary
#    4-mode mixture used before. Not the literal computed curve, but matches its
#    qualitative shape: one main mode + asymmetric shoulders.
y_target = (
    1.0  * gaussian(x, mu=0.2, sigma=0.4)    # dominant, fairly sharp peak
    + 0.15 * gaussian(x, mu=-1.0, sigma=0.5)   # small left shoulder
    + 0.25 * gaussian(x, mu=1.8, sigma=1.0)    # broader, lower right tail
)
save_density(y_target, COLOR_TARGET, "target_complex")

# 3. SR, single-step (t=0): a narrow, sharp peak centered near the target's dominant
#    mode (mu=0.2, not at the source's location -- the model converges TOWARD the
#    target) -- much tighter than source, tightest of the two SR variants. Informed by
#    the real fixed-y0 measurement (single-step std was ~0.02% of the source's std);
#    not literally that ratio here (would render as an invisible line), but kept as
#    the narrowest of the three peaks to preserve the real qualitative ordering.
y_sr_single = gaussian(x, mu=0.2, sigma=0.12)
save_density(y_sr_single, COLOR_SR_SINGLE, "sr_sharp_singlestep")

# 4. SR, multi-step (uniform-t, e.g. 16 steps): same location, but noticeably wider
#    than the single-step peak -- informed by the real measurement showing multi-step
#    preserves ~24x more spread than single-step, while still being nowhere near as
#    wide as the source (real ratio was still <1% of source's spread). The exact
#    sigma below is illustrative, not the literal real ratio, chosen so the ordering
#    (source > multi-step > single-step) reads clearly at this scale.
y_sr_multi = gaussian(x, mu=0.2, sigma=0.32)
save_density(y_sr_multi, COLOR_SR_MULTI, "sr_multistep")

print("\ndone")
