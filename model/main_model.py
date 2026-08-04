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

class VelocityWrapper(ModelWrapper):
    """Adapts base_model(x, cond, t) to the (x, t, **extras) signature ODESolver expects."""
    def forward(self, x, t, y0, **extras):
        # torchdiffeq calls with a scalar t shared across the batch; base_model's
        # positional encoding expects one t value per batch element, as in the
        # original hand-rolled loop's torch.full((B,), ...).
        if t.dim() == 0:
            t = t.expand(x.shape[0])
        return self.model(x, y0, t)

class FlowMatching(nn.Module):
    """Conditional rectified-flow (conditional-OT flow matching) for ECG restoration.

    Straight-line conditional-OT path between a noisy version of the condition
    and the clean signal:
        X_0 (source) = y0 + sigma_min * noise
        X_1 (target) = x0
        X_t = (1 - t) * X_0 + t * X_1,  t in [0, 1]
    The base_model predicts the velocity dX_t/dt directly (standard flow_matching
    convention, e.g. CondOTProbPath's own docstring example: mse_loss(path_sample.dx_t,
    model(x_t, t))). Sampling is delegated to flow_matching's own ODESolver instead of
    a hand-rolled loop, so the integration method/step size follow the library's
    conventions (torchdiffeq under the hood).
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
        # estimate x1_pred from the current velocity prediction and re-anchor the next
        # state to the straight line between the *original* source x_init and x1_pred,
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

        # training-time distribution for t: "uniform" (default) or "lognorm", which
        # concentrates samples around the mid-path region (sigmoid of a Gaussian, as in
        # RFMSR/SD3) instead of spreading them evenly over [0, 1].
        self.time_dist = config_diff.get("time_dist", "uniform")
        self.lognorm_mu = float(config_diff.get("lognorm_mu", 0.0))
        self.lognorm_sigma = float(config_diff.get("lognorm_sigma", 1.0))

        # velocity loss type: "mse" (default) or "l1"
        self.loss_type = config_diff.get("loss_type", "mse")

        self.path = CondOTProbPath()

    def _apply_component(self, x):
        if self.component == "none":
            return x
        trend = moving_average_decompose(x, self.component_kernel_size)
        return trend if self.component == "trend" else x - trend

    def _sample_t(self, B, device):
        if self.time_dist == "lognorm":
            rnd = torch.randn(B, device=device)
            return torch.sigmoid(rnd * self.lognorm_sigma + self.lognorm_mu)
        return torch.rand(B, device=device)

    def flow_matching_q_sample(self, x0, y0, t, noise=None):
        """
        Forward process (conditional-OT path):
        X_0 (source) = y0 + sigma_min * noise
        X_1 (target) = x0
        x0: clean HR
        y0: degraded condition
        t: [B] in [0, 1]
        """
        noise = default(noise, lambda: torch.randn_like(x0))
        x_source = y0 + self.sigma_min * noise
        return self.path.sample(x_0=x_source, x_1=x0, t=t)

    def flow_matching_p_losses(self, x0, y0, t=None, noise=None):
        x0 = self._apply_component(x0)
        y0 = self._apply_component(y0)
        B, C, L = x0.shape

        if t is None:
            t = self._sample_t(B, device=x0.device)

        path_sample = self.flow_matching_q_sample(x0, y0, t, noise=noise)

        v_pred = self.model(path_sample.x_t, y0, t)
        if self.loss_type == "l1":
            return F.l1_loss(v_pred, path_sample.dx_t)
        return F.mse_loss(v_pred, path_sample.dx_t)

    @torch.no_grad()
    def flow_matching_sample_loop(self, y0):
        y0 = self._apply_component(y0)
        x_init = y0 + self.sigma_min * torch.randn_like(y0)  # start from noisy condition at t=0

        if self.self_correct:
            return self._self_correcting_sample_loop(x_init, y0)

        # ODESolver subclasses nn.Module; built locally (not as a self.* attribute) so it
        # doesn't get auto-registered as a submodule and duplicate self.model's params
        # under a "solver.*" prefix in state_dict(), which would break existing checkpoints.
        solver = ODESolver(velocity_model=VelocityWrapper(self.model))
        return solver.sample(
            x_init=x_init,
            step_size=1.0 / self.num_steps,
            method=self.ode_method,
            time_grid=torch.tensor([0.0, 1.0], device=y0.device),
            y0=y0,
        )

    @torch.no_grad()
    def _self_correcting_sample_loop(self, x_init, y0):
        B = y0.shape[0]
        ts = torch.linspace(0.0, 1.0, self.num_steps + 1, device=y0.device)
        x_t = x_init
        for i in range(self.num_steps):
            t_cur = ts[i].expand(B)
            v_pred = self.model(x_t, y0, t_cur)
            x1_pred = x_t + (1.0 - ts[i]) * v_pred  # implied clean-signal estimate
            t_next = ts[i + 1]
            x_t = (1.0 - t_next) * x_init + t_next * x1_pred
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