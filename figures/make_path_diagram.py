"""
Schematic optimal-transport path diagram (style reference: MOTFM paper Fig 1a),
but with the path shapes honestly matching what we actually measured on real data
(path_shape_local_pca.png): multi-step and single-step paths are both close to
straight and nearly overlap, NOT dramatically curved-vs-straight. Illustrative
contours (idealized 2D Gaussians), not computed from real signal data -- this is
a schematic diagram, matching the reference figure's own style.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

OUT_DIR = "./dist_panels"
os.makedirs(OUT_DIR, exist_ok=True)

COLOR_SOURCE = "#EFEABB"
COLOR_TARGET = "#558467"
COLOR_MULTI = "#333333"
COLOR_SINGLE = "#cf4a55"

SOURCE_CENTER = np.array([0.0, 0.0])
TARGET_CENTER = np.array([8.0, 1.0])

def gaussian_2d(X, Y, center, sigma):
    return np.exp(-0.5 * (((X - center[0]) / sigma) ** 2 + ((Y - center[1]) / sigma) ** 2))

x = np.linspace(-4, 12, 400)
y = np.linspace(-4, 6, 400)
X, Y = np.meshgrid(x, y)

Z_source = gaussian_2d(X, Y, SOURCE_CENTER, sigma=1.6)
# target: one dominant mode + a smaller secondary mode nearby, hinting at the real
# data manifold's mild complexity without overcrowding the path illustration
Z_target = (
    1.0 * gaussian_2d(X, Y, TARGET_CENTER, sigma=1.3)
    + 0.45 * gaussian_2d(X, Y, TARGET_CENTER + np.array([1.6, -2.0]), sigma=0.9)
)

fig, ax = plt.subplots(figsize=(8, 6))
ax.contour(X, Y, Z_source, levels=6, colors=COLOR_SOURCE, linewidths=1.2)
ax.contourf(X, Y, Z_source, levels=6, colors=[COLOR_SOURCE] * 6, alpha=0.10)
ax.contour(X, Y, Z_target, levels=6, colors=COLOR_TARGET, linewidths=1.2)
ax.contourf(X, Y, Z_target, levels=6, colors=[COLOR_TARGET] * 6, alpha=0.10)

# multi-step path: real measurement showed this is close to straight with only a
# faint wobble -- a slight sinusoidal deviation from the straight line, MUCH milder
# than a dramatically curved cartoon trajectory
t = np.linspace(0, 1, 17)  # 16 steps -> 17 points, matches num_steps=16
straight = SOURCE_CENTER[None, :] * (1 - t)[:, None] + TARGET_CENTER[None, :] * t[:, None]
perp = np.array([-(TARGET_CENTER[1] - SOURCE_CENTER[1]), TARGET_CENTER[0] - SOURCE_CENTER[0]])
perp = perp / np.linalg.norm(perp)
wobble_amplitude = 0.22  # small, honest wobble -- not a dramatic curve
wobble = wobble_amplitude * np.sin(t * np.pi * 2.5)[:, None] * (4 * t * (1 - t))[:, None]
multi_path = straight + wobble * perp[None, :]

# single-step path: one direct straight jump between the same two endpoints
single_path = np.stack([SOURCE_CENTER, TARGET_CENTER], axis=0)

ax.plot(multi_path[:, 0], multi_path[:, 1], "o-", color=COLOR_MULTI, markersize=5,
        linewidth=1.6, label="Multi-step path (16 steps)", zorder=5)
ax.plot(single_path[:, 0], single_path[:, 1], "-", color=COLOR_SINGLE, linewidth=3,
        label="Single-step (t=0) direct jump", zorder=4, alpha=0.9)
ax.annotate("", xy=TARGET_CENTER, xytext=SOURCE_CENTER + 0.85 * (TARGET_CENTER - SOURCE_CENTER),
            arrowprops=dict(arrowstyle="-|>", color=COLOR_SINGLE, lw=3), zorder=4)

ax.scatter(*SOURCE_CENTER, marker="s", s=90, color=COLOR_SOURCE, edgecolor="black", linewidth=0.8, zorder=6)
ax.scatter(*TARGET_CENTER, marker="*", s=220, color=COLOR_TARGET, edgecolor="black", linewidth=0.8, zorder=6)

ax.text(SOURCE_CENTER[0], SOURCE_CENTER[1] - 1.3, "X$_0$ (Source)", ha="center", fontsize=11, fontweight="bold", color=COLOR_SOURCE)
ax.text(TARGET_CENTER[0], TARGET_CENTER[1] + 1.8, "X$_1$ (Target)", ha="center", fontsize=11, fontweight="bold", color=COLOR_TARGET)

ax.set_title("Real-data-informed OT path: both paths are close to straight and nearly overlap\n"
             "(measured on real periodic-branch trajectories, see path_shape_local_pca.png)", fontsize=10)
ax.legend(fontsize=9, loc="lower right")
ax.set_xticks([])
ax.set_yticks([])
for spine in ax.spines.values():
    spine.set_visible(False)
fig.tight_layout()
out_path = os.path.join(OUT_DIR, "ot_path_diagram.png")
fig.savefig(out_path, dpi=180)
print(f"saved {out_path}")
