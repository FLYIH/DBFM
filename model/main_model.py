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


#####################################################################
def exists(x):
    return x is not None

def default(val, d):
    if exists(val):
        return val
    return d() if isfunction(d) else d

class FlowMatching(nn.Module):
    """Conditional rectified-flow (conditional-OT flow matching) for ECG restoration.

    Straight-line conditional-OT path between a noisy version of the condition
    and the clean signal:
        X_0 (source) = y0 + sigma_min * noise
        X_1 (target) = x0
        X_t = (1 - t) * X_0 + t * X_1,  t in [0, 1]
    The base_model predicts the velocity dX_t/dt directly (standard flow_matching
    convention, e.g. CondOTProbPath's own docstring example: mse_loss(path_sample.dx_t,
    model(x_t, t))), and Euler-integrates it at sampling time.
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

        self.path = CondOTProbPath()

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
        B, C, L = x0.shape

        if t is None:
            t = torch.rand(B, device=x0.device)

        path_sample = self.flow_matching_q_sample(x0, y0, t, noise=noise)

        v_pred = self.model(path_sample.x_t, y0, t)
        return F.mse_loss(v_pred, path_sample.dx_t)

    @torch.no_grad()
    def flow_matching_sample_loop(self, y0):
        x_t = y0 + self.sigma_min * torch.randn_like(y0)  # start from noisy condition at t=0
        dt = 1.0 / self.num_steps
        for i in range(self.num_steps):
            t = torch.full((y0.size(0),), i * dt, device=y0.device)
            v_pred = self.model(x_t, y0, t)
            x_t = x_t + v_pred * dt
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