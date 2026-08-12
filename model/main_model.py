import os
import sys
import torch
import torch.nn.functional as F
import torch.nn as nn
from inspect import isfunction

# vendored copy of https://github.com/facebookresearch/flow_matching lives in FM/flow_matching
_FLOW_MATCHING_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "flow_matching")
if _FLOW_MATCHING_ROOT not in sys.path:
    sys.path.insert(0, _FLOW_MATCHING_ROOT)
from flow_matching.path import CondOTProbPath
from flow_matching.solver import ODESolver
from flow_matching.utils import ModelWrapper

from model.denoising_model_small import Conv1d
from utils.loss_function import SI_SDR_LOSS  # reused for x0-domain loss, same as ResShift


#####################################################################
def exists(x):
    return x is not None

def default(val, d):
    if exists(val):
        return val
    return d() if isfunction(d) else d

def moving_average_decompose(x, kernel_size):
    """Autoformer-style trend extraction: replicate-padded moving average along
    the time (last) dim. x: (B, C, L). Returns a tensor of the same shape."""
    if kernel_size <= 1:
        return x
    pad_left = (kernel_size - 1) // 2
    pad_right = kernel_size - 1 - pad_left
    x_padded = F.pad(x, (pad_left, pad_right), mode='replicate')
    return F.avg_pool1d(x_padded, kernel_size=kernel_size, stride=1)

def colored_noise(x, kernel_size, band):
    """Band-limited unit-variance noise, reusing moving_average_decompose as a
    low-pass filter so the noise's spectral content matches what a given
    component actually needs: band="low" keeps only the smoothed component
    (matches "trend"), band="high" keeps the residual (matches "periodic").
    Renormalized to unit variance so sigma_min keeps the same meaning
    regardless of band -- only the spectral shape changes, not the energy."""
    white = torch.randn_like(x)
    low = moving_average_decompose(white, kernel_size)
    colored = low if band == "low" else white - low
    return colored / colored.std()

class ITFAlign(nn.Module):
    """Lightweight learned refinement of the (optionally trend/periodic-decomposed)
    condition y0, approximating the SRT paper's Implicit Time Function (ITF)
    without touching the dataloader's low-res sample extraction. Applied after
    component decomposition, so each of the two independently-trained
    trend/periodic branches learns its own component-specific alignment,
    mirroring how the paper's ITF operates on ls/lτ separately rather than on
    the undecomposed condition. Trained end-to-end via the flow-matching loss
    (no separate loss needed)."""
    def __init__(self, channels=12, hidden=32, kernel_size=9):
        super().__init__()
        self.net = nn.Sequential(
            Conv1d(channels, hidden, kernel_size, padding=kernel_size // 2, padding_mode='reflect'),
            nn.LeakyReLU(0.2),
            Conv1d(hidden, hidden, kernel_size, padding=kernel_size // 2, padding_mode='reflect'),
            nn.LeakyReLU(0.2),
            Conv1d(hidden, channels, kernel_size, padding=kernel_size // 2, padding_mode='reflect'),
        )

    def forward(self, y0):
        return y0 + self.net(y0)

class VelocityWrapper(ModelWrapper):
    """Adapts base_model(x, cond, t) to the (x, t, **extras) signature ODESolver expects.

    Handles both parameterizations:
      - "velocity": model directly outputs v_pred, pass through.
      - "x0": model outputs x0_pred (= raw_out + y0, ResShift-style); convert to
        velocity via v = (x0_pred - x_t) / (1 - t), with t clamped away from 1
        to avoid the division blowing up near the end of the path.
    """
    def __init__(self, model, parameterization="velocity", t_eps=1e-3):
        super().__init__(model)
        self.parameterization = parameterization
        self.t_eps = t_eps

    def forward(self, x, t, y0, **extras):
        # torchdiffeq calls with a scalar t shared across the batch; base_model's
        # positional encoding expects one t value per batch element, as in the
        # original hand-rolled loop's torch.full((B,), ...).
        if t.dim() == 0:
            t = t.expand(x.shape[0])

        if self.parameterization == "x0":
            t_safe = torch.clamp(t, max=1.0 - self.t_eps)
            x0_pred = self.model(x, y0, t) + y0
            denom = (1.0 - t_safe).view(-1, *([1] * (x.dim() - 1)))
            return (x0_pred - x) / denom

        return self.model(x, y0, t)

class FlowMatching(nn.Module):
    """Conditional rectified-flow (conditional-OT flow matching) for ECG restoration.

    Straight-line conditional-OT path between a noisy version of the condition
    and the clean signal:
        X_0 (source) = y0 + sigma_min * noise
        X_1 (target) = x0
        X_t = (1 - t) * X_0 + t * X_1,  t in [0, 1]
    The base_model predicts the velocity dX_t/dt directly by default (standard
    flow_matching convention, e.g. CondOTProbPath's own docstring example:
    mse_loss(path_sample.dx_t, model(x_t, t))), or can instead predict x0 directly
    (config: diffusion.parameterization = "x0", ResShift-style x0_pred = model(...)
    + y0, loss in signal space) — see ITFAlign/VelocityWrapper for how the two
    parameterizations interact with the rest of the pipeline. Sampling is delegated
    to flow_matching's own ODESolver instead of a hand-rolled loop, so the
    integration method/step size follow the library's conventions (torchdiffeq
    under the hood).
    """
    def __init__(self, base_model, config, device, conditional=True):
        super().__init__()
        self.device = device
        self.model = base_model
        self.config = config
        self.conditional = conditional

        config_diff = config["diffusion"]

        self.num_steps = config_diff["num_steps"]
        # noise scale used to build the source distribution X_0 = y0 + sigma_min * noise
        self.sigma_min = float(config_diff.get("sigma_min", 0.0))
        self.ode_method = config_diff.get("ode_method", "euler")

        # self-correcting sampler: at each step, re-derive the implied clean-signal
        # estimate x1_pred and take a *local* DDIM/posterior-mean-style step from the
        # *current* x_t toward x1_pred (fraction (t_next-t_cur)/(1-t_cur) of the way),
        # instead of naively extrapolating the (possibly locally-inaccurate) velocity.
        # Same NFE budget as plain Euler (one model call per step).
        self.self_correct = bool(config_diff.get("self_correct", False))

        # optional trend/periodic decomposition (Autoformer-style moving-average
        # split), applied to both x0 and y0 before the flow-matching math below.
        # "none" (default) is a no-op, so untouched checkpoints/CLI calls behave
        # exactly as before this option existed.
        self.component = config_diff.get("component", "none")
        assert self.component in ("none", "trend", "periodic")
        self.component_kernel_size = int(config_diff.get("component_kernel_size", 51))

        # optional: shape the source noise's spectrum to match the component
        # being generated (low-pass for "trend", high-pass for "periodic")
        # instead of plain white noise, reusing moving_average_decompose as the
        # filter. "False" (default) is a no-op -- always white noise, exactly
        # matching behavior before this option existed. Only meaningful when
        # component != "none".
        self.colored_noise = bool(config_diff.get("colored_noise", False))
        # cutoff for the noise coloring filter, independent from component_kernel_size
        # (which was chosen for QRS-width reasons on the *signal* split). Defaults to
        # component_kernel_size for backward compatibility; set based on the actual
        # downsampling Nyquist cutoff instead: kernel_size ~= sample_rate / cutoff_hz,
        # where cutoff_hz = (sample_rate / downsample_rate) / 2 is the highest frequency
        # the LR signal can represent.
        self.noise_kernel_size = int(config_diff.get("noise_kernel_size", self.component_kernel_size))

        # optional lightweight ITF-style learned refinement of y0 (see ITFAlign
        # docstring); "False" (default) is a no-op, self.itf isn't even built.
        self.use_itf = bool(config_diff.get("use_itf", False))
        self.itf_channels = int(config_diff.get("itf_channels", 12))
        if self.use_itf:
            # train.py/inference.py don't call .to(device) on the FlowMatching
            # wrapper itself (only on base_model), so this submodule must be
            # placed on-device explicitly here.
            self.itf = ITFAlign(channels=self.itf_channels).to(device)

        # training-time distribution for t: "uniform" (default) or "lognorm", which
        # concentrates samples around the mid-path region (sigmoid of a Gaussian, as in
        # RFMSR/SD3) instead of spreading them evenly over [0, 1].
        self.time_dist = config_diff.get("time_dist", "uniform")
        self.lognorm_mu = float(config_diff.get("lognorm_mu", 0.0))
        self.lognorm_sigma = float(config_diff.get("lognorm_sigma", 1.0))

        # velocity loss type: "mse" (default) or "l1"
        self.loss_type = config_diff.get("loss_type", "mse")

        # output parameterization: "velocity" (default, original behavior) predicts
        # dX_t/dt directly; "x0" predicts the clean signal directly (ResShift-style
        # x0_pred = model(...) + y0) and trains/evaluates the loss in signal space
        # (optionally + SI-SDR), converting to velocity only where the ODE solver
        # needs it (VelocityWrapper). Equivalent up to a 1/(1-t) reweighting of the
        # velocity loss; since that blows up as t->1, t is clamped to [0, 1-t_eps]
        # everywhere (training and sampling) whenever this mode is on.
        self.parameterization = config_diff.get("parameterization", "velocity")
        assert self.parameterization in ("velocity", "x0")
        self.t_eps = float(config_diff.get("t_eps", 1e-3))
        # weight on the SI-SDR term when using x0-domain loss (mirrors ResShift's
        # structure_loss: l1 + 0.01 * sisdr). Only used when parameterization="x0".
        self.sisdr_weight = float(config_diff.get("sisdr_weight", 0.01))

        self.path = CondOTProbPath()

    def _apply_component(self, x):
        if self.component == "none":
            return x
        trend = moving_average_decompose(x, self.component_kernel_size)
        return trend if self.component == "trend" else x - trend

    def _sample_noise(self, x):
        if self.colored_noise and self.component in ("trend", "periodic"):
            band = "low" if self.component == "trend" else "high"
            return colored_noise(x, self.noise_kernel_size, band)
        return torch.randn_like(x)

    def _sample_t(self, B, device):
        if self.time_dist == "lognorm":
            rnd = torch.randn(B, device=device)
            t = torch.sigmoid(rnd * self.lognorm_sigma + self.lognorm_mu)
        else:
            t = torch.rand(B, device=device)

        if self.parameterization == "x0":
            # keep t away from 1 so (x0 - x_t)/(1-t) never explodes, and so the
            # model always sees a well-posed target during training too
            t = torch.clamp(t, max=1.0 - self.t_eps)
        return t

    def flow_matching_q_sample(self, x0, y0, t, noise=None):
        """
        Forward process (conditional-OT path):
        X_0 (source) = y0 + sigma_min * noise
        X_1 (target) = x0
        x0: clean HR
        y0: degraded condition
        t: [B] in [0, 1]
        """
        noise = default(noise, lambda: self._sample_noise(x0))
        x_source = y0 + self.sigma_min * noise
        return self.path.sample(x_0=x_source, x_1=x0, t=t)

    def _velocity_loss(self, v_pred, v_target):
        if self.loss_type == "l1":
            return F.l1_loss(v_pred, v_target)
        return F.mse_loss(v_pred, v_target)

    def _x0_loss(self, x0_pred, x0):
        if self.loss_type == "l1":
            base = F.l1_loss(x0_pred, x0)
        else:
            base = F.mse_loss(x0_pred, x0)
        if self.sisdr_weight > 0:
            base = base + self.sisdr_weight * SI_SDR_LOSS(x0_pred, x0)
        return base

    def flow_matching_p_losses(self, x0, y0, t=None, noise=None):
        x0 = self._apply_component(x0)
        y0 = self._apply_component(y0)
        if self.use_itf:
            y0 = self.itf(y0)
        B, C, L = x0.shape

        if t is None:
            t = self._sample_t(B, device=x0.device)

        path_sample = self.flow_matching_q_sample(x0, y0, t, noise=noise)

        if self.parameterization == "x0":
            # model predicts a residual added to y0, exactly like ResShift's
            # x0_pred = model(x_t, y0, eta_t) + y0
            x0_pred = self.model(path_sample.x_t, y0, t) + y0
            return self._x0_loss(x0_pred, x0)

        v_pred = self.model(path_sample.x_t, y0, t)
        return self._velocity_loss(v_pred, path_sample.dx_t)

    @torch.no_grad()
    def flow_matching_sample_loop(self, y0):
        y0 = self._apply_component(y0)
        if self.use_itf:
            y0 = self.itf(y0)
        x_init = y0 + self.sigma_min * self._sample_noise(y0)  # start from noisy condition at t=0

        if self.self_correct:
            return self._self_correcting_sample_loop(x_init, y0)

        # ODESolver subclasses nn.Module; built locally (not as a self.* attribute) so it
        # doesn't get auto-registered as a submodule and duplicate self.model's params
        # under a "solver.*" prefix in state_dict(), which would break existing checkpoints.
        solver = ODESolver(
            velocity_model=VelocityWrapper(
                self.model, parameterization=self.parameterization, t_eps=self.t_eps
            )
        )
        t_end = 1.0 - self.t_eps if self.parameterization == "x0" else 1.0
        return solver.sample(
            x_init=x_init,
            step_size=1.0 / self.num_steps,
            method=self.ode_method,
            time_grid=torch.tensor([0.0, t_end], device=y0.device),
            y0=y0,
        )

    @torch.no_grad()
    def _self_correcting_sample_loop(self, x_init, y0):
        B = y0.shape[0]
        t_max = 1.0 - self.t_eps if self.parameterization == "x0" else 1.0
        ts = torch.linspace(0.0, t_max, self.num_steps + 1, device=y0.device)
        x_t = x_init
        for i in range(self.num_steps):
            t_cur = ts[i].expand(B)
            if self.parameterization == "x0":
                x1_pred = self.model(x_t, y0, t_cur) + y0
            else:
                v_pred = self.model(x_t, y0, t_cur)
                x1_pred = x_t + (1.0 - ts[i]) * v_pred  # implied clean-signal estimate
            t_next = ts[i + 1]
            # local step from the *current* x_t toward x1_pred, covering the fraction
            # of the remaining distance-to-go implied by (t_next-t_cur)/(1-t_cur) --
            # DDIM/posterior-mean style, unlike re-anchoring to the original x_init.
            step_frac = ((t_next - ts[i]) / (1.0 - ts[i])).expand(B)
            step_frac = step_frac.view(B, *([1] * (x_t.dim() - 1)))
            x_t = x_t + step_frac * (x1_pred - x_t)
        return x_t

    @torch.no_grad()
    def sample(self, y0):
        return self.flow_matching_sample_loop(y0)

    @torch.no_grad()
    def denoising(self, y0):
        return self.flow_matching_sample_loop(y0)

    def forward(self, x0, y0, *args, **kwargs):
        return self.flow_matching_p_losses(x0, y0, *args, **kwargs)


class EMA(object):
    def __init__(self, mu=0.999):
        self.mu = mu
        self.shadow = {}

    def register(self, module):
        for name, param in module.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self, module):
        for name, param in module.named_parameters():
            if param.requires_grad:
                self.shadow[name].data = (1. - self.mu) * param.data + self.mu * self.shadow[name].data

    def ema(self, module):
        for name, param in module.named_parameters():
            if param.requires_grad:
                param.data.copy_(self.shadow[name].data)

    def ema_copy(self, module):
        module_copy = type(module)(module.config).to(module.config.device)
        module_copy.load_state_dict(module.state_dict())
        self.ema(module_copy)
        return module_copy

    def state_dict(self):
        return self.shadow

    def load_state_dict(self, state_dict):
        self.shadow = state_dict