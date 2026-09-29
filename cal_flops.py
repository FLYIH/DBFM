### Calculate FM (Flow Matching, trend+periodic two-branch) FLOPs / MACs / Params / NFE ###
#
# FM's reported main result (RESULTS.md: fm_trend005_t_zero_periodic_t_zero, 10-shot) sums two
# independently-trained ConditionalModel denoisers -- one for the "trend" component
# (model_pth/FM_l1_trend_t_zero.pth, sigma_min=0.05) and one for "periodic"
# (model_pth/FM_l1_periodic_t_zero.pth, sigma_min=0.2) -- see FM/run.sh's "t=0 only" section
# and inference.py's --pth_path/--pth_path_2. Both branches use the exact same ConditionalModel
# architecture as DiSR-ECG (model/denoising_model_small.py is byte-identical between the two
# projects), so the same Mamba fast-path gaps apply and are corrected the same way; see
# DiSR-ECG/cal_flops.py's header for why (in_proj / dt_proj bypass nn.Linear's hook via raw
# matmuls, and the selective-scan recurrence is never a submodule).
#
# NFE (single shot, i.e. one full ODE trajectory, not the 10-shot ensemble average that
# inference.py's --shots does): FM's ODESolver (flow_matching/solver/ode_solver.py) wraps
# torchdiffeq.odeint with a fixed step_size=1/num_steps and method="euler" over time_grid
# [0,1] -- a fixed-step Euler integrator evaluates the velocity model once per step, i.e.
# exactly `num_steps` calls to reach t=1 (unlike DiSR-ECG's reverse-diffusion loop, which is
# `num_steps - 1`). The main config runs --num_steps 1, so NFE = 1 call *per branch*, i.e.
# 2 total network evaluations (trend once + periodic once) to produce one output sample.
#
# Usage (inside the msecg environment):
#   pip install calflops
#   python cal_flops.py

import argparse
import torch

from model.denoising_model_small import ConditionalModel


def macs_selective_scan_ref(B=1, L=256, D=768, N=16, with_D=True, with_Z=False, with_Group=True):
    """
    Analytic MAC count for the Mamba selective-scan recurrence.
    Adapted from https://github.com/state-spaces/mamba/issues/110, called directly with runtime
    shapes instead of matching it to an fvcore jit-traced graph node.
    """
    import numpy as np

    def get_flops_einsum(input_shapes, equation):
        np_arrs = [np.zeros(s) for s in input_shapes]
        optim = np.einsum_path(equation, *np_arrs, optimize="optimal")[1]
        for line in optim.split("\n"):
            if "optimized flop" in line.lower():
                # divided by 2 because we count MACs (multiply-add as one unit)
                return float(np.floor(float(line.split(":")[-1]) / 2))

    macs = 0
    macs += get_flops_einsum([[B, D, L], [D, N]], "bdl,dn->bdln")
    if with_Group:
        macs += get_flops_einsum([[B, D, L], [B, N, L], [B, D, L]], "bdl,bnl,bdl->bdln")
    else:
        macs += get_flops_einsum([[B, D, L], [B, D, N, L], [B, D, L]], "bdl,bdnl,bdl->bdln")

    in_for_flops = B * D * N
    if with_Group:
        in_for_flops += get_flops_einsum([[B, D, N], [B, D, N]], "bdn,bdn->bd")
    else:
        in_for_flops += get_flops_einsum([[B, D, N], [B, N]], "bdn,bn->bd")
    macs += L * in_for_flops

    if with_D:
        macs += B * D * L
    if with_Z:
        macs += B * D * L

    return macs


def calc_conditional_model(device, batch_size, n_leads, signal_length, feats):
    """Single ConditionalModel branch: calflops raw pass + Mamba fast-path correction.
    Returns (corrected_flops, corrected_macs, params) for one denoiser call."""
    model = ConditionalModel(feats=feats, in_channels=n_leads).to(device)
    model.eval()

    x_t = torch.randn(batch_size, n_leads, signal_length, device=device)
    y0 = torch.randn(batch_size, n_leads, signal_length, device=device)
    t = torch.rand(batch_size, device=device)

    from mamba_ssm.modules.mamba_simple import Mamba as MambaCore

    mamba_shapes = []

    def _capture_shape(module, inputs):
        hidden_states = inputs[0]
        b, l, d_model = hidden_states.shape
        mamba_shapes.append((module, b, l, d_model))

    hooks = [
        m.register_forward_pre_hook(_capture_shape)
        for m in model.modules()
        if isinstance(m, MambaCore)
    ]

    from calflops import calculate_flops

    flops, macs, params = calculate_flops(
        model=model,
        args=[x_t, y0, t],
        output_as_string=False,
        print_results=False,
    )

    for h in hooks:
        h.remove()

    missing_macs = 0
    for module, b, l, d_model in mamba_shapes:
        d_inner = module.d_inner
        d_state = module.d_state
        dt_rank = module.dt_rank

        in_proj_macs = b * l * d_model * (2 * d_inner)
        dt_proj_macs = b * l * dt_rank * d_inner
        scan_macs = macs_selective_scan_ref(
            B=b, L=l, D=d_inner, N=d_state, with_D=True, with_Z=True, with_Group=True
        )
        missing_macs += in_proj_macs + dt_proj_macs + scan_macs

    corrected_macs = macs + missing_macs
    corrected_flops = flops + missing_macs * 2

    print(f"  raw calflops:       FLOPs {flops/1e9:.4f} G  MACs {macs/1e9:.4f} G  Params {params/1e6:.4f} M")
    print(f"  {len(mamba_shapes)} Mamba layers, recovered missing MACs: {missing_macs/1e9:.4f} G")
    print(f"  corrected:          FLOPs {corrected_flops/1e9:.4f} G  MACs {corrected_macs/1e9:.4f} G")

    return corrected_flops, corrected_macs, params


def main():
    parser = argparse.ArgumentParser(description="Calculate FM (trend+periodic) FLOPs, single shot")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--n_leads", type=int, default=12)
    parser.add_argument("--signal_length", type=int, default=5000, help="model operates at full HR length -- unlike MSECG/DiSR-ECG's upsampling models, FlowMatching's ConditionalModel(x_t, y0, t) always takes x_t/y0 already at signal_length (y0 is the linearly-upsampled LR condition, see inference.py)")
    parser.add_argument("--feats", type=int, default=80, help="matches config/base.yaml train.feats and both FM_l1_trend_t_zero.pth/FM_l1_periodic_t_zero.pth checkpoints (4.580184 M params each)")
    parser.add_argument("--num_steps", type=int, default=1, help="Euler ODE steps per branch; main reported config (run.sh's 't=0 only' section) uses --num_steps 1. NFE per branch = num_steps (fixed-step Euler evaluates once per step over [0,1]); config/base.yaml's default of 16 is for the earlier multi-step configs, not the current main result")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    print("=== trend branch (FM_l1_trend_t_zero.pth architecture) ===")
    trend_flops, trend_macs, trend_params = calc_conditional_model(
        device, args.batch_size, args.n_leads, args.signal_length, args.feats
    )

    print("\n=== periodic branch (FM_l1_periodic_t_zero.pth architecture) ===")
    periodic_flops, periodic_macs, periodic_params = calc_conditional_model(
        device, args.batch_size, args.n_leads, args.signal_length, args.feats
    )

    single_step_flops = trend_flops + periodic_flops
    single_step_macs = trend_macs + periodic_macs
    total_params = trend_params + periodic_params

    print(f"\n=== combined system, Params ===")
    print(f"Params: {total_params/1e6:.4f} M  (trend {trend_params/1e6:.4f} M + periodic {periodic_params/1e6:.4f} M)")

    print(f"\n=== combined system, one Euler step each branch (NFE=1 per branch, 2 total network calls) ===")
    print(f"FLOPs: {single_step_flops/1e9:.4f} G  MACs: {single_step_macs/1e9:.4f} G")

    n_calls_per_branch = args.num_steps
    total_flops = single_step_flops * n_calls_per_branch
    total_macs = single_step_macs * n_calls_per_branch

    print(f"\n=== combined system, single-shot sampling cost (num_steps={args.num_steps} per branch, "
          f"NFE={2 * n_calls_per_branch} total network calls) ===")
    print(f"FLOPs: {total_flops/1e9:.4f} G  MACs: {total_macs/1e9:.4f} G  Params: {total_params/1e6:.4f} M")


if __name__ == "__main__":
    main()
