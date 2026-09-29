# Method Report: Flow-Matching-Based ECG Super-Resolution

> **Backbone provenance notice.** The denoiser network (`ConditionalModel`,
> detailed in Section 1.1) is **adopted directly from the DiSR-ECG baseline**
> — same architecture, same hyperparameters, not a contribution of this work.
> It is reused unchanged specifically so that the comparison against DiSR-ECG
> isolates the effect of the *algorithm* (this work's flow-matching recipe vs.
> DiSR-ECG's ResShift diffusion) rather than architecture differences. This
> must be stated explicitly in the paper's method/experimental-setup section
> wherever the backbone is introduced, to avoid implying the architecture
> itself is novel.

## Notation

| Symbol | Meaning |
|---|---|
| `y` | LR condition |
| `x_0` | LR-centered source state |
| `x_t` | flow state |
| `x_1` | HR target |
| `u_t` | target vector field |
| `v_theta` | learned vector field |
| `x̂_1` | reconstructed HR ECG |
| `L / H` | low- / high-frequency components |

## 1. Problem Setup

Given a low-resolution (LR), noise-corrupted 12-lead ECG signal `y`, the task
is to reconstruct the corresponding high-resolution ground-truth signal `x_1`.
`y` is constructed from `x_1` via a fixed, three-stage degradation pipeline:

1. **Bandpass filtering**: a 2nd-order Butterworth bandpass (1-45 Hz) is
   applied to the clean 500 Hz signal.
2. **Downsampling**: the filtered signal is decimated by a factor of 10
   (simulating a low sampling-rate acquisition device).
3. **Noise injection**: realistic noise sampled from the MIT-BIH Noise Stress
   Test Database (NSTDB) is added to the decimated signal at a controlled SNR.

The degraded, decimated signal is then linearly interpolated back to the
original length, so both `x_1` and `y` are tensors of shape `(12, 5000)`
(12 leads, 5000 samples at 500 Hz, i.e. 10-second windows). This preprocessing
pipeline is held fixed throughout the study; every method below operates on
identical `(y, x_1)` pairs.

**Backbone.** The denoiser network (`ConditionalModel`) is **shared verbatim
with the DiSR-ECG baseline**, so that the comparison between this method and
DiSR-ECG isolates the effect of the *generative algorithm* (flow matching vs.
ResShift diffusion) rather than architecture differences. (MSECG, the other
baseline, uses a different architecture — a PixelShuffle-based super-resolution
network operating directly on the raw low-resolution signal — so comparisons
against MSECG reflect both architecture and algorithm differences, not
algorithm alone.)

### 1.1 Backbone Architecture (adopted from DiSR-ECG — not a contribution)

`ConditionalModel` is a dual-stream, bidirectional-Mamba convolutional network
with `feats=80` channels and `in_channels=12`:

- **Two parallel streams**, `stream_x` (processes the current flow state `x_t`)
  and `stream_cond` (processes the LR condition `y`), each with an identical
  6-stage backbone:
  `Conv1d(9) -> HNFBlock(dilation=1) -> Mamba1DBlock -> HNFBlock(dilation=2) -> Mamba1DBlock -> Mamba1DBlock`.
- **`HNFBlock`** (harmonic/multi-kernel filter block): applies four parallel
  dilated convolutions with kernel sizes `{3, 5, 9, 15}` (same dilation,
  quarter-width each), concatenates them, splits the result into two halves
  via a `9`-kernel conv (one half instance-normalized, one left raw),
  concatenates and applies LeakyReLU, then a second `9`-kernel conv, with a
  residual connection around the whole block. This gives each stage a
  multi-scale receptive field before the sequence model sees it.
- **`Mamba1DBlock`**: `depth=2` stacked bidirectional Mamba state-space blocks
  (`MambaBlock`, run forward+backward and concatenated), each followed by a
  `Conv1d(kernel=15) -> BatchNorm -> SELayer` merge back to `d_model`
  channels, with a residual connection around the full 2-layer stack.
- **Time/scale conditioning (`Bridge`)**: the scalar flow-matching time `t` is
  first sinusoidally embedded (`PositionalEncoding`, transformer-style
  `sin`/`cos` features at `dim=feats`), then injected into `stream_x`'s output
  at **every stage** via a `Bridge` module: `Conv1d(3) -> FeatureWiseAffine`,
  where `FeatureWiseAffine` uses affine (FiLM-style) modulation — a small
  `Linear -> SiLU -> Linear` MLP maps the time embedding to a per-channel
  `(gamma, beta)` pair, and `x <- (1+gamma) * x + beta`.
- **Cross-stream fusion**: at each of the 6 stages, `stream_cond`'s activation
  is updated as `cond <- stream_cond_layer(cond) + bridge(stream_x_output, t_embed)`
  — i.e. the time-conditioned state-stream feature is additively injected into
  the condition stream at every depth, not just at the input.
- **Output head**: a final `Conv1d(kernel=9)` projects the fused `feats`-channel
  representation back to 12 leads, producing the predicted vector field
  `v_theta(x_t, y, t)`.

This architecture and all hyperparameters above (`feats=80`, kernel sizes,
Mamba depth) are identical to DiSR-ECG's denoiser; nothing in this section is
a contribution of this work — it is documented here for completeness since the
report is intended to support a full method write-up.

## 2. Base Formulation: Conditional-OT Flow Matching

The method is built on **conditional-OT flow matching** (equivalently,
"rectified flow"): a straight-line probability path between a noisy version of
the condition and the clean target.

```
x_0 (source)  = y + sigma_min * epsilon,      epsilon ~ N(0, I)
x_1 (target)  = HR ground truth
x_t           = (1 - t) * x_0 + t * x_1,        t in [0, 1]
```

Because the path is linear, the target vector field is **constant along the
path**:

```
u_t(x_t, y) = x_1 - x_0 = x_1 - y - sigma_min * epsilon      (independent of t)
```

The network `v_theta(x_t, y, t)` described in Section 1.1 is trained to
regress this target with an L1 loss:

```
L_CFM = E_{(x_1,y), t, epsilon} [ || v_theta(x_t, y, t) - u_t ||_1 ]
```

**Terminology note.** This qualifies as *conditional flow matching* (CFM) in
both the technical and applied senses: (i) per Lipman et al. 2023 / Tong et al.
2023, CFM refers to constructing the source-target coupling `(x_0, x_1)`
per-example rather than from a fixed reference distribution — `x_0 = y +
sigma_min * epsilon` is built conditionally on each example's `y`, satisfying
this definition directly; (ii) the network additionally takes `y` as an
explicit input, matching the more colloquial sense of "conditional
generation." Note also that `x_0` is *data-dependent* (built from the
degraded observation `y`), not a fixed reference prior like `N(0, I)` — this
places the method closer to the diffusion/flow **bridge** family (e.g. I2SB,
InDI, Brownian Bridge diffusion, and ResShift, which DiSR-ECG is built on)
than to unconditional-prior flow matching work (e.g. MOT-FM, ProbeFlow,
Trajectory Flow Matching) that starts every sample from `N(0, I)` and relies
solely on side-information conditioning of the network.

**Sampling.** At inference, the learned ODE `dx_t/dt = v_theta(x_t, y, t)` is
integrated from `t=0` (`x_0 = y + sigma_min * epsilon`) to `t=1` via a
fixed-step Euler solver. With `num_steps=1`, this collapses to a single
network evaluation:

```
x̂_1 = x_0 + v_theta(x_0, y, t=0)
```

This baseline formulation (and the shared backbone) is common ground with
DiSR-ECG. The contributions below are the algorithmic choices layered on top
of it.

## 3. Contributions / Novel Components

### 3.1 Frequency-Decomposed Dual-Branch Flow Matching

**What it is.** Instead of training a single flow-matching model on the raw
signal, both `x_1` and `y` are decomposed into a **low-frequency component**
(`L`, a smoothed version capturing the signal's slow-varying envelope/baseline)
and a **high-frequency component** (`H`, the residual, capturing sharp
morphology such as the QRS complex), using an Autoformer-style moving-average
decomposition:

```
x^L = MovingAverage_K(x)      (K = 51 samples @ 500Hz, ~100ms, ~QRS width)
x^H = x - x^L
```

applied independently to `x_1` (giving `x_1^L`, `x_1^H`) and to `y` (giving
`y^L`, `y^H`). This decomposition is exact and invertible (`x^L + x^H = x`).
Two independent flow-matching models are trained — one per frequency band,
each with its own `v_theta` — by substituting the band-specific pair
`(y^L, x_1^L)` or `(y^H, x_1^H)` for `(y, x_1)` throughout Section 2's
formulation. Their outputs are summed at inference to reconstruct the full
signal:

```
x̂_1 = x̂_1^L + x̂_1^H
```

Each branch is free to use its own hyperparameters (noise scale, decomposition
kernel size, time-sampling curriculum; see Sections 3.2-3.3), since the two
bands have structurally different statistics (`L` is smooth and low-variance;
`H` is sparse, high-variance, and concentrated around the QRS complex).

**Suggested name:** *Frequency-Decomposed Dual-Branch Flow Matching* (or
*Low/High-Frequency Dual-Branch Flow Matching*). The decomposition operator
itself is directly adapted from Autoformer's "series decomposition block" (Wu
et al., *Autoformer: Decomposition Transformers with Auto-Correlation for
Long-Term Series Forecasting*, NeurIPS 2021), where it is used to split a
*trend* and *seasonal* component for time-series forecasting — worth citing
explicitly, since the operator is reused verbatim; the novelty here is
repurposing it as a **conditioning/target decomposition for a conditional
generative flow**, applied independently to both the condition `y` and the
target `x_1` before the flow-matching objective is ever computed, rather than
as a forecasting-model input feature.

**Why it matters.** An oracle diagnostic (substituting the ground-truth `L` or
`H` component into the reconstruction while keeping the other branch's real
model output) showed that **the `H` branch is the dominant bottleneck** for
reconstruction quality — oracle-perfect `H` substitution gives far more
headroom than oracle-perfect `L` substitution. This motivated concentrating
subsequent optimization effort (noise scale, time-sampling curriculum) on the
`H` branch specifically (Sections 3.2-3.3).

### 3.2 Branch-Specific Noise Scale (`sigma_min` tuning)

Each branch uses an independently tuned `sigma_min` (the scale of the noise
`epsilon` added to build the source state `x_0 = y^{L/H} + sigma_min *
epsilon`): a small value for the `L` branch, a substantially larger value for
the `H` branch. This is a direct consequence of 3.1's finding — since `H` is
the harder sub-problem, it benefits from more source-distribution exploration
during training (a larger perturbation forces the network to learn a more
robust denoising map), whereas `L` is smooth and easy enough that a small
`sigma_min` suffices; an excessively large `sigma_min` on either branch
degrades quality by pushing `x_0` too far from the data manifold the network
was trained to map back from.

### 3.3 Deployment-Aligned (Zero-Time) Training — headline contribution

**The observation.** With `num_steps=1`, Euler-integration inference *always*
queries the vector field network at exactly `t=0` — a single evaluation from
the source state directly to the target, with no intermediate points ever
visited. However, standard flow-matching training samples `t ~
Uniform[0,1]`, so **the majority of training signal is spent on `(x_t, t)`
pairs that a 1-step deployed model will never see at inference.** While the
target vector field `u_t` is mathematically t-invariant along the
straight-line path (Section 2), the *input* `x_t` and how much information it
reveals about the answer varies sharply with `t` — large-`t` inputs already
leak most of the answer (easy, since `x_t` is close to `x_1` by construction),
while `t=0` inputs are the hardest, most information-poor case, and also the
*only* case that matters for 1-step deployment.

**The method.** Restrict (or bias) the training-time distribution of `t`
toward 0, closing this train-inference mismatch. Three variants were
implemented, forming a spectrum from the original uniform baseline to full
alignment:

- `time_dist = "uniform"` (baseline): `t ~ Uniform[0, 1]`.
- `time_dist = "power"`: `t = u^gamma`, `u ~ Uniform[0,1]`, `gamma > 1` — a
  soft version that concentrates probability mass near `t=0` (density
  `~ t^{1/gamma - 1}`) while still occasionally sampling larger `t`.
- `time_dist = "zero"`: `t` is *always* exactly 0 — full alignment between the
  training-time marginal and the single-step deployment distribution. In this
  limit, training degenerates to a **single, maximally-corrupted denoising
  task**: the network only ever has to learn the map `(x_0, y) -> x_1 - x_0`
  at the source state, never at any partially-interpolated point along the
  path.

**Why it matters.** Because the input distribution the network is trained on
now exactly matches the input distribution it will see at 1-step deployment,
there is no distributional shift between training and inference for the
single-step regime — every gradient step directly optimizes the exact
quantity that will be evaluated at test time, rather than spending most of
training capacity on a broader, deployment-irrelevant range of `t`. This
produced the single largest improvement observed across the entire study, and
is the primary contribution that allows a **1-NFE** (single denoiser call per
branch) deployment to match or exceed a multi-step diffusion baseline
(DiSR-ECG) that requires many more denoiser calls on the identical backbone.

This `time_dist=zero` training scheme is the "ZT" (Zero-Time) in the overall
method name **ZTDFM** (Section 5). Conceptually it is related to (but distinct
from) diffusion-distillation ideas that restrict/re-couple training to match a
target few-step sampling trajectory (e.g., *consistency models*, and rectified
flow's own "reflow" straightening procedure) — worth a sentence in related
work, since the mechanism here (restricting the training-time marginal, not
distillation from a teacher) is simpler than those but addresses the same
underlying mismatch.

## 4. Full Pipeline (for diagramming)

**Training (per branch, independently for `L` / `H`):**
1. Load paired `(y, x_1)` — LR condition and HR target.
2. Decompose both via moving average: `x_1 -> {x_1^L, x_1^H}`, same for `y -> {y^L, y^H}`.
3. Sample `t` according to the branch's time curriculum (Section 3.3); fixed
   at 0 for the winning "zero-time" configuration.
4. Sample source noise `epsilon ~ N(0, I)`.
5. Build `x_0 = y^{L/H} + sigma_min * epsilon` (branch-specific `sigma_min`, Section 3.2).
6. Build `x_t = (1-t) x_0 + t * x_1^{L/H}` (reduces to `x_t = x_0` when `t=0`).
7. Forward `v_pred = ConditionalModel(x_t, y^{L/H}, t)`.
8. Compute target `u_t = x_1^{L/H} - x_0` and L1 loss; backprop.

**Inference (both branches, then summed):**
1. Build `x_0 = y^{L/H} + sigma_min * epsilon` for each branch.
2. Single Euler step: `x̂_1^{L/H} = x_0 + v_theta(x_0, y^{L/H}, t=0)`.
3. Sum: `x̂_1 = x̂_1^L + x̂_1^H`.

## 5. Overall Method Name: ZTDFM

Putting the pieces together, the full method is named:

> **ZTDFM — Zero-Time Decomposed Flow Matching** for ECG Super-Resolution — a
> dual-branch conditional flow-matching framework that (i) decomposes the
> signal into low-frequency (`L`) and high-frequency (`H`) components
> (Autoformer-style), each handled by an independently-tuned flow-matching
> branch (Sections 3.1-3.2), and (ii) specializes training to the
> single-step deployment regime by restricting the flow's time variable to
> `t=0` (Section 3.3), so that the training-time input distribution exactly
> matches the distribution seen during 1-NFE deployment.
