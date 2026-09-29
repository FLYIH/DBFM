### Measure FM (trend+periodic) real-time factor (RTF) on real PTB-XL test signals ###
#
# RTF = model wall-clock inference time / signal duration, for a single-shot sample: one
# Euler step through the trend branch + one Euler step through the periodic branch, summed
# (matches inference.py's `pred = model.denoising(cond); pred += model_2.denoising(cond)`
# body of its `for _ in range(shots)` loop, here with shots=1). The reported main result
# (RESULTS.md's fm_trend005_t_zero_periodic_t_zero) uses shots=10, which multiplies this
# wall time ~10x on top of what's measured here -- single shot per the agreed convention.
# batch_size is fixed to 1. Does not write any output files.
#
# Usage (inside the msecg environment):
#   python rtf_bench.py --device cuda:2 \
#       --pth_path ./model_pth/FM_l1_trend_t_zero.pth --component trend --sigma_min 0.05 \
#       --pth_path_2 ./model_pth/FM_l1_periodic_t_zero.pth --component_2 periodic --sigma_min_2 0.2

import argparse
import time
import statistics
import torch

from model.main_model import FlowMatching
from model.denoising_model_small import ConditionalModel
from utils.dataloader import get_dataset_filelist, ecg_test_dataset


def _load_flow_matching_model(pth_path, feats, diff_cfg, device):
    base_model = ConditionalModel(feats).to(device)
    model = FlowMatching(base_model, {'diffusion': diff_cfg}, device)
    model.load_state_dict(torch.load(pth_path, map_location=device))
    model.to(device).eval()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--feats', type=int, default=80)
    parser.add_argument('--pth_path', type=str, default='./model_pth/FM_l1_trend_t_zero.pth')
    parser.add_argument('--component', type=str, default='trend')
    parser.add_argument('--sigma_min', type=float, default=0.05)
    parser.add_argument('--pth_path_2', type=str, default='./model_pth/FM_l1_periodic_t_zero.pth')
    parser.add_argument('--component_2', type=str, default='periodic')
    parser.add_argument('--sigma_min_2', type=float, default=0.2)
    parser.add_argument('--component_kernel_size', type=int, default=51)
    parser.add_argument('--colored_noise', action=argparse.BooleanOptionalAction, default=True, help='must match how --pth_path/--pth_path_2 were trained; use --no-colored_noise for the *_ablation_color.pth checkpoints')
    parser.add_argument('--num_steps', type=int, default=1)
    parser.add_argument('--ode_method', type=str, default='euler')
    parser.add_argument('--downsample_rate', type=int, default=10)
    parser.add_argument('--signal_length', type=int, default=5000)
    parser.add_argument('--sample_rate', type=int, default=500)
    parser.add_argument('--input_testing_file', type=str, default='./dataset_index/test.txt')
    parser.add_argument('--device', type=str, default='cuda:2')
    parser.add_argument('--n_warmup', type=int, default=15)
    parser.add_argument('--n_trials', type=int, default=100)
    opt = parser.parse_args()

    device = torch.device(opt.device if torch.cuda.is_available() else 'cpu')

    train_cfg = {
        'downsample_rate': opt.downsample_rate,
        'signal_length': opt.signal_length,
        'input_testing_file': opt.input_testing_file,
    }
    diff_cfg = {
        'num_steps': opt.num_steps,
        'sigma_min': opt.sigma_min,
        'ode_method': opt.ode_method,
        'component': opt.component,
        'component_kernel_size': opt.component_kernel_size,
        'colored_noise': opt.colored_noise,
    }

    model = _load_flow_matching_model(opt.pth_path, opt.feats, diff_cfg, device)

    model_2 = None
    if opt.pth_path_2:
        diff_cfg_2 = {**diff_cfg, 'component': opt.component_2, 'sigma_min': opt.sigma_min_2}
        model_2 = _load_flow_matching_model(opt.pth_path_2, opt.feats, diff_cfg_2, device)

    test_indexes = get_dataset_filelist(train_cfg, mode='test_clean')
    dataset = ecg_test_dataset(test_indexes, train_cfg)
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False)

    signal_duration_s = opt.signal_length / opt.sample_rate

    times = []
    it = iter(loader)
    with torch.no_grad():
        for i in range(opt.n_warmup + opt.n_trials):
            cond, _, _ = next(it)
            cond = cond.to(device)

            if device.type == 'cuda':
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            pred = model.denoising(cond)
            if model_2 is not None:
                pred = pred + model_2.denoising(cond)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            t1 = time.perf_counter()

            if i >= opt.n_warmup:
                times.append(t1 - t0)

    import numpy as np
    times_ms = np.array(times) * 1000
    mean_t = statistics.mean(times)
    std_t = statistics.stdev(times)
    p95 = np.percentile(times_ms, 95)
    p99 = np.percentile(times_ms, 99)
    rtf = mean_t / signal_duration_s

    n_branches = 2 if model_2 is not None else 1
    print(f"device={opt.device}  batch_size=1  n_warmup={opt.n_warmup}  n_trials={opt.n_trials}  num_steps={opt.num_steps} per branch "
          f"(NFE={opt.num_steps * n_branches} total, {n_branches} branch(es))")
    print(f"mean inference time: {mean_t*1000:.3f} ± {std_t*1000:.3f} ms")
    print(f"p95: {p95:.3f} ms  p99: {p99:.3f} ms")
    print(f"signal duration: {signal_duration_s:.3f} s")
    print(f"RTF: {rtf:.6f}  (1/RTF = {1/rtf:.1f}x real-time)")


if __name__ == '__main__':
    main()
