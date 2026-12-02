import torch
import torch.nn.functional as F
import torch.nn as nn
from inspect import isfunction

# https://github.com/facebookresearch/flow_matching (pip install flow_matching)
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
    def __init__(self, model):
        super().__init__(model)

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
    convention, e.g. CondOTProbPath's own docstring example:
    mse_loss(path_sample.dx_t, model(x_t, t))). Sampling is delegated to
    flow_matching's own ODESolver instead of a hand-rolled loop, so the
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

        # optional trend/periodic decomposition (Autoformer-style moving-average
        # split), applied to both x0 and y0 before the flow-matching math below.
        # "none" (default) is a no-op, so untouched checkpoints/CLI calls behave
        # exactly as before this option existed.
        self.component = config_diff.get("component", "none")
        assert self.component in ("none", "trend", "periodic")
        self.component_kernel_size = int(config_diff.get("component_kernel_size", 51))

        # training-time distribution for t: "mixture_power" (default; 50% t=0 +
        # 50% t=u^gamma), "power" (t = u^gamma, u~U(0,1); gamma>1 concentrates
        # toward t=0), "uniform" or "mixture_uniform". "power"/"mixture_power" exist to close the train-inference gap for
        # num_steps=1 sampling, which (Euler, single step) only ever queries the
        # model at t=0 -- under plain "uniform", most training capacity goes toward
        # t values that 1-step inference never visits.
        self.time_dist = config_diff.get("time_dist", "mixture_power")
        if self.time_dist not in ("power", "uniform", "mixture_power", "mixture_uniform"):
            raise ValueError(f"unknown time_dist: {self.time_dist!r}")
        self.time_power_gamma = float(config_diff.get("time_power_gamma", 2.0))

        # velocity loss type: "mse" (default) or "l1"
        self.loss_type = config_diff.get("loss_type", "mse")

        self.path = CondOTProbPath()

    def _apply_component(self, x):
        if self.component == "none":
            return x
        trend = moving_average_decompose(x, self.component_kernel_size)
        return trend if self.component == "trend" else x - trend

    def _sample_noise(self, x):
        return torch.randn_like(x)

    def _sample_t(self, B, device):
        if self.time_dist == "power":
            u = torch.rand(B, device=device)
            return u ** self.time_power_gamma
        if self.time_dist == "mixture_power":
            # 50% exact t=0 (full single-step specialization) + 50% t=u^gamma
            # (retains some coverage of larger t for multi-step robustness).
            # Cf. Esser et al. 2024-style logit-normal schedules that reserve
            # half the batch for exact t=0.
            u = torch.rand(B, device=device)
            power_t = u ** self.time_power_gamma
            is_zero = torch.rand(B, device=device) < 0.5
            return torch.where(is_zero, torch.zeros(B, device=device), power_t)
        if self.time_dist == "mixture_uniform":
            # 50% exact t=0 + 50% t~Uniform(0,1) (no power concentration on the
            # non-zero half, unlike mixture_power) -- isolates whether the t=0
            # spike alone (without also skewing the remaining half toward 0)
            # already captures most of the benefit of concentrating at t=0.
            u = torch.rand(B, device=device)
            is_zero = torch.rand(B, device=device) < 0.5
            return torch.where(is_zero, torch.zeros(B, device=device), u)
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
        noise = default(noise, lambda: self._sample_noise(x0))
        x_source = y0 + self.sigma_min * noise
        return self.path.sample(x_0=x_source, x_1=x0, t=t)

    def _velocity_loss(self, v_pred, v_target):
        if self.loss_type == "l1":
            return F.l1_loss(v_pred, v_target)
        return F.mse_loss(v_pred, v_target)

    def flow_matching_p_losses(self, x0, y0, t=None, noise=None):
        x0 = self._apply_component(x0)
        y0 = self._apply_component(y0)
        B, C, L = x0.shape

        if t is None:
            t = self._sample_t(B, device=x0.device)

        path_sample = self.flow_matching_q_sample(x0, y0, t, noise=noise)

        v_pred = self.model(path_sample.x_t, y0, t)
        return self._velocity_loss(v_pred, path_sample.dx_t)

    @torch.no_grad()
    def flow_matching_sample_loop(self, y0):
        y0 = self._apply_component(y0)
        x_init = y0 + self.sigma_min * self._sample_noise(y0)  # start from noisy condition at t=0

        # ODESolver subclasses nn.Module; built locally (not as a self.* attribute) so it
        # doesn't get auto-registered as a submodule and duplicate self.model's params
        # under a "solver.*" prefix in state_dict(), which would break existing checkpoints.
        solver = ODESolver(velocity_model=VelocityWrapper(self.model))
        return solver.sample(
            x_init=x_init,
            step_size=1.0 / self.num_steps,
            method="euler",
            time_grid=torch.tensor([0.0, 1.0], device=y0.device),
            y0=y0,
        )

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