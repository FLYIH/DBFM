"""
Trajectory curvature diagnostic for the FlowMatching sampler.

Goal: check whether the learned ODE trajectories (x_t, t=0..1) are close to
straight lines, or whether they bend a lot. This determines whether Euler
integration (and therefore few-step / 1-step ODE sampling) can be accurate,
independent of solver order.

Mirrors model/main_model.py's FlowMatching.flow_matching_sample_loop() /
VelocityWrapper (plain Euler path, not the self-correcting sampler), so the
curvature shown here is the one that --num_steps/--ode_method in
inference.py actually has to integrate.

Usage (single component branch, e.g. the periodic branch of fm_trend_periodic):
    python trajectory_curvature.py \
        --pth_path ./model_pth/FM_l1_periodic_k51.pth \
        --component periodic --component_kernel_size 51 \
        --n_examples 8 --pick snr_extremes \
        --out_dir ./curvature_out/periodic

Run it once per checkpoint (e.g. once for the trend branch, once for the
periodic branch, once for a --component none baseline) to compare curvature
across them.
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model.main_model import FlowMatching
from model.denoising_model_small import ConditionalModel
from utils.dataloader import test_dataset, ecg_test_dataset, get_dataset_filelist


def _load_flow_matching_model(pth_path, feats, diff_cfg, device):
    # same pattern as inference.py's _load_flow_matching_model
    base_model = ConditionalModel(feats).to(device)
    model = FlowMatching(base_model, {'diffusion': diff_cfg}, device)
    model.load_state_dict(torch.load(pth_path, map_location=device))
    model.to(device).eval()
    return model


def pick_indices(testing_indexes, train_cfg, mode, n_examples, strategy):
    """'first': just take the first n_examples. 'snr_extremes': split n_examples
    between the lowest-SNR and highest-SNR cases in info_{mode}.csv, so the
    curvature plot contrasts an easy (high-SNR) case against a hard (low-SNR)
    one. Only meaningful for mode in (ptbxl, cpsc, chapman), where test_dataset
    looks up a per-file SNR from noise_dir/info_{mode}.csv."""
    n_examples = min(n_examples, len(testing_indexes))
    if strategy == "first" or mode not in ("ptbxl", "cpsc", "chapman"):
        return list(range(n_examples))

    csv_name = f"info_{mode}.csv"
    mix_csv = pd.read_csv(train_cfg['noise_dir'].rstrip('/') + '/' + csv_name)
    csv_filename = mix_csv.filename.to_list()
    snr_list = mix_csv.SNR.to_list()

    def lookup_snr(raw):
        # same filename normalization as test_dataset.__getitem__
        if '_' in raw:
            fname = str(int(raw.split('_')[0]))
        elif raw.startswith('A') or raw.startswith('JS'):
            fname = raw
        else:
            fname = raw
        key = int(fname) if fname.isdigit() else fname
        try:
            return snr_list[csv_filename.index(key)]
        except ValueError:
            return None

    scored = []
    for i, path in enumerate(testing_indexes):
        raw = path.split('/')[-1]
        snr = lookup_snr(raw)
        if snr is not None:
            scored.append((snr, i))
    scored.sort(key=lambda p: p[0])

    if not scored:
        print("no SNR info found for this test list, falling back to --pick first")
        return list(range(n_examples))

    half = max(1, n_examples // 2)
    picked = scored[:half] + scored[-half:]
    print(f"picked (SNR, index) pairs: {picked}")
    return [i for _, i in picked]


@torch.no_grad()
def collect_trajectory(fm_model, y0, device):
    """
    Runs the plain fixed-step Euler sampling loop manually (mirrors
    FlowMatching.flow_matching_sample_loop's non-self-correct path /
    VelocityWrapper.forward) so we can record every intermediate x_t.

    Returns: (traj, ts) where traj is a list of tensors
    [x_0, x_1, ..., x_num_steps] each shaped (1, C, L), and ts is the
    corresponding np.array of time values.
    """
    y0 = fm_model._apply_component(y0)
    if fm_model.use_itf:
        y0 = fm_model.itf(y0)

    x_init = y0 + fm_model.sigma_min * torch.randn_like(y0)
    t_end = 1.0 - fm_model.t_eps if fm_model.parameterization == "x0" else 1.0
    ts = torch.linspace(0.0, t_end, fm_model.num_steps + 1, device=device)

    traj = [x_init.clone()]
    x_t = x_init
    B = y0.shape[0]

    for i in range(fm_model.num_steps):
        t_cur = ts[i].expand(B)
        if fm_model.parameterization == "x0":
            x0_pred = fm_model.model(x_t, y0, t_cur) + y0
            denom = max(1.0 - ts[i].item(), fm_model.t_eps)
            v_pred = (x0_pred - x_t) / denom
        else:
            v_pred = fm_model.model(x_t, y0, t_cur)

        dt = (ts[i + 1] - ts[i]).item()
        x_t = x_t + v_pred * dt
        traj.append(x_t.clone())

    return traj, ts.cpu().numpy()


def deviation_from_straight_line(traj):
    """
    For each intermediate t, measures ||x_t - straight_line(t)|| where
    straight_line(t) linearly interpolates between the trajectory's own
    start (traj[0]) and end (traj[-1]). Normalized by the start-end distance
    so the metric is comparable across examples with different signal scales.

    Returns: np.array of shape (num_steps+1,), 0 at both endpoints by
    construction.
    """
    x_start = traj[0]
    x_end = traj[-1]
    n_steps = len(traj) - 1
    endpoint_dist = torch.norm(x_end - x_start).item() + 1e-8

    devs = []
    for i, x_t in enumerate(traj):
        alpha = i / n_steps
        straight_point = (1 - alpha) * x_start + alpha * x_end
        dev = torch.norm(x_t - straight_point).item() / endpoint_dist
        devs.append(dev)
    return np.array(devs)


def plot_deviation_curves(all_devs, ts, names, out_path):
    plt.figure(figsize=(6, 4))
    for name, devs in zip(names, all_devs):
        plt.plot(ts, devs, alpha=0.7, label=name)
    plt.xlabel("t")
    plt.ylabel("normalized deviation from straight line")
    plt.title("Trajectory curvature (0 = perfectly straight)")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"saved {out_path}")


def plot_pca_trajectories(all_traj, names, out_path):
    """
    Flattens each trajectory's points, stacks across all examples, fits one
    shared PCA (so trajectories are visually comparable), then plots each
    trajectory as a curve in 2D PCA space with start/end markers.
    """
    from sklearn.decomposition import PCA

    flat_points = []
    example_boundaries = []
    for traj in all_traj:
        for x_t in traj:
            flat_points.append(x_t.flatten().cpu().numpy())
        example_boundaries.append(len(traj))

    flat_points = np.stack(flat_points, axis=0)  # (n_examples * (num_steps+1), D)
    pca = PCA(n_components=2)
    proj = pca.fit_transform(flat_points)

    plt.figure(figsize=(6, 6))
    idx = 0
    for name, n_pts in zip(names, example_boundaries):
        pts = proj[idx: idx + n_pts]
        idx += n_pts
        plt.plot(pts[:, 0], pts[:, 1], marker="o", markersize=2, alpha=0.6, label=name)
        plt.scatter(pts[0, 0], pts[0, 1], marker="s", s=40, color="green")   # start (t=0)
        plt.scatter(pts[-1, 0], pts[-1, 1], marker="*", s=80, color="red")  # end (t=1)
    plt.title("Sampling trajectories in PCA space\n(square=start/t=0, star=end/t=1)")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"saved {out_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=str, default='0', help='CUDA_VISIBLE_DEVICES')
    parser.add_argument('--feats', type=int, default=80)
    parser.add_argument('--pth_path', type=str, required=True)
    parser.add_argument('--pth_path_2', type=str, default=None, help='second checkpoint to compare curvature against (e.g. the periodic branch when --pth_path/--component is the trend branch)')
    parser.add_argument('--component_2', type=str, default=None, choices=['none', 'trend', 'periodic'], help='component for --pth_path_2; required if --pth_path_2 is set, and must differ from --component')
    # data (same defaults as inference.py)
    parser.add_argument('--downsample_rate', type=int, default=10)
    parser.add_argument('--signal_length', type=int, default=5000)
    parser.add_argument('--noise_dir', type=str, default='/data/member1/user_fanyi000/nstdb/')
    parser.add_argument('--input_testing_file', type=str, default='/home/fanyi000/FM/dataset_index/test.txt')
    parser.add_argument('--input_ecg_testing_file', type=str, default='/home/fanyi000/FM/dataset_index/ecg_test.txt')
    parser.add_argument('--input_cpsc_testing_file', type=str, default='/home/fanyi000/FM/dataset_index/cpsc_test.txt')
    parser.add_argument('--input_code_testing_file', type=str, default='/home/fanyi000/FM/dataset_index/code_test.txt')
    parser.add_argument('--mode', type=str, default='ptbxl', help='ptbxl, cpsc, chapman, test_clean, test_ecg, test_cpsc')
    # flow matching / must match the checkpoint being loaded
    parser.add_argument('--num_steps', type=int, default=16)
    parser.add_argument('--sigma_min', type=float, default=0.05)
    parser.add_argument('--ode_method', type=str, default='euler')
    parser.add_argument('--component', type=str, default='none', choices=['none', 'trend', 'periodic'])
    parser.add_argument('--component_kernel_size', type=int, default=51)
    parser.add_argument('--use_itf', action='store_true')
    parser.add_argument('--parameterization', type=str, default='velocity', choices=['velocity', 'x0'])
    parser.add_argument('--t_eps', type=float, default=1e-3)
    # diagnostic-specific
    parser.add_argument('--n_examples', type=int, default=8)
    parser.add_argument('--pick', type=str, default='snr_extremes', choices=['first', 'snr_extremes'])
    parser.add_argument('--out_dir', type=str, default='./curvature_out')
    opt = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = opt.gpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(opt.out_dir, exist_ok=True)

    train_cfg = {
        'feats': opt.feats,
        'downsample_rate': opt.downsample_rate,
        'signal_length': opt.signal_length,
        'noise_dir': opt.noise_dir,
        'input_testing_file': opt.input_testing_file,
        'input_ecg_testing_file': opt.input_ecg_testing_file,
        'input_cpsc_testing_file': opt.input_cpsc_testing_file,
        'input_code_testing_file': opt.input_code_testing_file,
        'mode': opt.mode,
    }
    diff_cfg = {
        'num_steps': opt.num_steps,
        'sigma_min': opt.sigma_min,
        'ode_method': opt.ode_method,
        'self_correct': False,  # diagnostic wants the raw ODE path, not the re-anchored one
        'component': opt.component,
        'component_kernel_size': opt.component_kernel_size,
        'use_itf': opt.use_itf,
        'parameterization': opt.parameterization,
        't_eps': opt.t_eps,
    }

    if opt.pth_path_2 is not None:
        assert opt.component_2 is not None, "--component_2 is required when --pth_path_2 is set"
        assert opt.component_2 != opt.component, "--component_2 must differ from --component (trend+periodic, not the same component twice)"

    # (label, model) pairs -- label is just the component name, used to tag
    # every trajectory in the plots/AUC printout below.
    models = [(opt.component, _load_flow_matching_model(opt.pth_path, opt.feats, diff_cfg, device))]
    if opt.pth_path_2 is not None:
        diff_cfg_2 = {**diff_cfg, 'component': opt.component_2}
        models.append((opt.component_2, _load_flow_matching_model(opt.pth_path_2, opt.feats, diff_cfg_2, device)))

    testing_indexes = get_dataset_filelist(train_cfg, mode=opt.mode)
    if opt.mode in ("ptbxl", "cpsc", "chapman"):
        dataset = test_dataset(testing_indexes, train_cfg, opt.mode)
    else:
        dataset = ecg_test_dataset(testing_indexes, train_cfg)

    chosen = pick_indices(testing_indexes, train_cfg, opt.mode, opt.n_examples, opt.pick)

    all_traj, all_devs, names = [], [], []
    per_branch_devs = {label: [] for label, _ in models}
    for idx in chosen:
        cond, target, name = dataset[idx]
        y0 = cond.unsqueeze(0).to(device)
        x0 = target.unsqueeze(0).to(device)

        for label, fm_model in models:
            traj, ts = collect_trajectory(fm_model, y0, device)
            devs = deviation_from_straight_line(traj)
            all_traj.append(traj)
            all_devs.append(devs)
            names.append(f"{label}:{name}")
            per_branch_devs[label].append(devs)

            # sanity check: how close does the sampled trajectory land to the
            # (component-decomposed) ground truth it was supposed to reach
            x0_component = fm_model._apply_component(x0)
            final_mse = torch.mean((traj[-1] - x0_component) ** 2).item()
            print(f"[{label}:{name}] final-step MSE vs ground-truth {label} component: {final_mse:.6f}")

    plot_deviation_curves(all_devs, ts, names, os.path.join(opt.out_dir, "deviation_curves.png"))
    plot_pca_trajectories(all_traj, names, os.path.join(opt.out_dir, "pca_trajectories.png"))

    print("\nmean deviation AUC (0 = perfectly straight, higher = more curved):")
    for label, devs_list in per_branch_devs.items():
        auc = np.mean([np.trapz(d, ts) for d in devs_list])
        print(f"  {label}: {auc:.4f}  (n={len(devs_list)})")
