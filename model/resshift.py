import numpy as np
import torch
import torch.nn.functional as F
import torch
import torch.nn as nn
import torch.optim as optim
from functools import partial
from tqdm import tqdm
from inspect import isfunction
import torchaudio
from torchaudio.transforms import Spectrogram
from utils.loss_function import SI_SDR_LOSS
from model.main_model import moving_average_decompose

def structure_loss(config, pred, gt):
    t = config.get("train", config)
    loss_type = t.get("loss", "mse")

    if loss_type == "l1_sisdr":
        l1 = F.l1_loss(pred, gt)
        sisdr = SI_SDR_LOSS(pred, gt)
        return l1 + 0.01 * sisdr
    
    if loss_type == "l1":
        return F.l1_loss(pred, gt)

    raise ValueError(f"Unknown loss type: {loss_type}")
    
#####################################################################
def exists(x):
    return x is not None

def default(val, d):
    if exists(val):
        return val
    return d() if isfunction(d) else d

class ResShift(nn.Module):
    def __init__(self, base_model, config, device, conditional=True):
        super().__init__()
        self.device = device
        self.model = base_model
        self.config = config
        self.device = device
        self.conditional = conditional
        
        config_diff = config["diffusion"]
        
        self.num_steps = config_diff["num_steps"]
        
        self.set_new_noise_schedule(config_diff, device)

        self.signal_scale = config_diff.get("signal_scale", 1.0)

        # optional trend/periodic decomposition (same helper/semantics as
        # FlowMatching in main_model.py): "none" (default) is a no-op.
        self.component = config_diff.get("component", "none")
        assert self.component in ("none", "trend", "periodic")
        self.component_kernel_size = int(config_diff.get("component_kernel_size", 51))

        self.eta_schedule, self.alpha_schedule = self.get_eta_schedule(self.num_steps)
        
    def get_eta_schedule(self, num_steps, eta_min=1e-4, eta_max=1.0, schedule="linear", p=0.8):
        """
        Returns eta_schedule[t] for t = 0 to num_steps
        """
        if schedule == "geometric":
            sqrt_eta_1 = np.sqrt(eta_min)
            sqrt_eta_T = np.sqrt(eta_max)

            T = num_steps
            b0 = np.exp((1 / (2 * (T - 1))) * np.log(eta_max / eta_min))

            t_vals = np.arange(0, T)
            beta_t = ((t_vals) / (T - 1)) ** p * (T - 1)

            sqrt_eta_t = sqrt_eta_1 * b0 ** beta_t
            eta_schedule = sqrt_eta_t ** 2

        elif schedule == "sigmoid":
            ts = np.linspace(-6, 6, num_steps)
            eta_schedule = eta_min + (eta_max - eta_min) * (1 / (1 + np.exp(-ts)))
        elif schedule == "quad":
            ts = np.linspace(0, 1, num_steps)
            eta_schedule = eta_min + (eta_max - eta_min) * ts**2
        elif schedule == "linear":
            eta_schedule = np.linspace(eta_min, eta_max, num_steps)
        elif schedule == "cosine":
            ts = np.linspace(0, np.pi, num_steps)
            eta_schedule = eta_min + (eta_max - eta_min) * (1 - np.cos(ts)) / 2
        else:
            raise NotImplementedError

        alpha_schedule = np.diff(eta_schedule, prepend=0)
        eta_tensor = torch.FloatTensor(eta_schedule)
        alpha_tensor = torch.FloatTensor(alpha_schedule)
        return eta_tensor.to(self.device), alpha_tensor.to(self.device)


    def set_new_noise_schedule(self, config_diff, device):
        self.eta_schedule, self.alpha_schedule = self.get_eta_schedule(
            num_steps=config_diff["num_steps"],
            eta_min=float(config_diff["eta_min"]),
            eta_max=float(config_diff["eta_max"]),
            schedule=config_diff["schedule"],
            p=config_diff["p"]
        )
        self.kappa_schedule = self.get_kappa_schedule(
            num_steps=config_diff["num_steps"],
            kappa_min=float(config_diff["kappa_min"]),
            kappa_max= float(config_diff["kappa_max"]),
            schedule=config_diff["kappa_schedule"]
        )

    def get_kappa_schedule(self, num_steps, kappa_min=0.5, kappa_max=2.0, schedule="linear"):
        if schedule == "linear":
            return torch.linspace(kappa_min, kappa_max, num_steps).to(self.device)
        elif schedule == "quad":
            ts = np.linspace(0, 1, num_steps)
            return torch.FloatTensor(kappa_min + (kappa_max - kappa_min) * ts**2).to(self.device)
        elif schedule == "const":
            return torch.full((num_steps,), kappa_min).to(self.device)

    def _apply_component(self, x):
        if self.component == "none":
            return x
        trend = moving_average_decompose(x, self.component_kernel_size)
        return trend if self.component == "trend" else x - trend

    def resshift_compute_mu_xt(self, x_t, x0_pred, eta_t, eta_t_prev):
        alpha_t = eta_t - eta_t_prev
        mu_t = (eta_t_prev / (eta_t + 1e-8)) * x_t + (alpha_t / (eta_t + 1e-8)) * x0_pred
        return mu_t

    @torch.no_grad()
    def resshift_p_sample(self, x_t, y0, eta_t, eta_t_prev, t):
        x0_pred = self.model(x_t, y0, eta_t) + y0
        mu_t = self.resshift_compute_mu_xt(x_t, x0_pred, eta_t, eta_t_prev)
        kappa = self.kappa_schedule[t]
        noise = torch.randn_like(x_t) * kappa * (eta_t_prev / eta_t * (eta_t - eta_t_prev)).sqrt()
        return mu_t + noise

    @torch.no_grad()
    def resshift_sample_loop(self, y0):
        y0 = self._apply_component(y0)
        B, C, L = y0.shape
        eta_schedule, alpha_schedule = self.eta_schedule, self.alpha_schedule
        eta_T = self.eta_schedule[-1]
        kappa_T = self.kappa_schedule[-1]
        x_t = y0 + kappa_T * (eta_T ** 0.5) * torch.randn_like(y0) * self.signal_scale # start from noisy LR
        for t in reversed(range(1, self.num_steps)):
            eta_t = eta_schedule[t].expand(B, 1, 1)
            eta_t_prev = eta_schedule[t - 1].expand(B, 1, 1)
            x_t = self.resshift_p_sample(x_t, y0, eta_t, eta_t_prev, t)
        return x_t

        
    @torch.no_grad()
    def sample(self, y0):
        return self.resshift_sample_loop(y0)

    @torch.no_grad()
    def denoising(self, y0):
        return self.resshift_sample_loop(y0)

    def resshift_q_sample(self, x0, y0, eta_t, kappa=1.0, noise=None):
        """
        Forward process: x_t = x0 + eta_t * (y0 - x0) + kappa * sqrt(eta_t) * noise
        x0: clean HR
        y0: LR condition
        eta_t: [B, 1] or scalar
        """
        noise = default(noise, lambda: torch.randn_like(x0))
        residual = y0 - x0
        if eta_t.dim() == 0:  # scalar
            eta_t = eta_t.view(1, 1, 1).expand(x0.size(0), 1, 1)
        elif eta_t.dim() == 2:  # [B, 1]
            eta_t = eta_t.unsqueeze(-1)  # [B, 1, 1]
        return x0 + eta_t * residual + kappa * (eta_t ** 0.5) * noise
    
    def resshift_p_losses(self, x0, y0, eta_t=None, kappa=1.0, noise=None):
        x0 = self._apply_component(x0)
        y0 = self._apply_component(y0)
        B, C, L = x0.shape

        if eta_t is None:
          t = torch.randint(1, self.num_steps, (1,), device=x0.device).item()
          eta_t = self.eta_schedule[t].expand(B, 1, 1) 
          kappa = self.kappa_schedule[t]
        else:
          kappa = self.kappa_schedule[-1]

        x_t = self.resshift_q_sample(x0, y0, eta_t, kappa=kappa, noise=noise)
        
        x0_pred = self.model(x_t, y0, eta_t) + y0
        return structure_loss(self.config, x0_pred, x0)

    def forward(self, x0, y0, *args, **kwargs):
        return self.resshift_p_losses(x0, y0, *args, **kwargs)
    
    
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