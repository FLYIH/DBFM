import os, argparse
import torch
import numpy as np
from model.main_model import FlowMatching
from model.denoising_model_small import ConditionalModel
from utils.dataloader import test_dataset, get_dataset_filelist, ecg_test_dataset
from tqdm import tqdm
import wfdb

def _load_flow_matching_model(pth_path, feats, diff_cfg, device):
    base_model = ConditionalModel(feats).to(device)
    model = FlowMatching(base_model, {'diffusion': diff_cfg}, device)
    model.load_state_dict(torch.load(pth_path))
    model.to(device).eval()
    return model

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # Model
    parser.add_argument('--gpu', type=str, default='0', help='CUDA_VISIBLE_DEVICES')
    parser.add_argument('--feats', type=int, default=80)
    parser.add_argument('--pth_path', type=str, default='/home/fanyi000/FM/model_pth/FM-50.pth')
    # Data
    parser.add_argument('--downsample_rate', type=int, default=10, help='downsampling factor for LR signals')
    parser.add_argument('--signal_length', type=int, default=5000)
    parser.add_argument('--noise_dir', type=str, default='/data/member1/user_fanyi000/nstdb/')
    parser.add_argument('--input_testing_file', type=str, default='/home/fanyi000/FM/dataset_index/test.txt')
    parser.add_argument('--input_ecg_testing_file', type=str, default='/home/fanyi000/FM/dataset_index/ecg_test.txt')
    parser.add_argument('--input_cpsc_testing_file', type=str, default='/home/fanyi000/FM/dataset_index/cpsc_test.txt')
    parser.add_argument('--input_code_testing_file', type=str, default='/home/fanyi000/FM/dataset_index/code_test.txt')
    parser.add_argument('--mode', type=str, default='test_clean', help='test, test_clean')
    parser.add_argument('--save_path', type=str, default='./sr_signal_1/')
    # Flow matching sampling
    parser.add_argument('--num_steps', type=int, default=16)
    parser.add_argument('--sigma_min', type=float, default=0.05)
    parser.add_argument('--ode_method', type=str, default='euler', help='torchdiffeq ODE solver, e.g. euler, heun2, midpoint, rk4')
    parser.add_argument('--self_correct', action='store_true', help='use self-correcting (x1_pred re-anchoring) sampler instead of the ODE solver')
    parser.add_argument('--component', type=str, default='none', choices=['none', 'trend', 'periodic'], help='decompose x0/y0 before flow matching')
    parser.add_argument('--component_kernel_size', type=int, default=51, help='moving-average window (samples) for trend/periodic split; must match training and, if set, --pth_path_2')
    parser.add_argument('--use_itf', action='store_true', help='use learned residual refinement of y0 (simplified ITF); must match the checkpoint(s) being loaded')
    parser.add_argument('--parameterization', type=str, default='velocity', choices=['velocity', 'x0'], help='must match the checkpoint(s) being loaded')
    parser.add_argument('--t_eps', type=float, default=1e-3, help='must match training when --parameterization x0')
    parser.add_argument('--pth_path_2', type=str, default=None, help='second checkpoint to sum with --pth_path (e.g. the periodic branch when --pth_path/--component is the trend branch)')
    parser.add_argument('--component_2', type=str, default=None, choices=['none', 'trend', 'periodic'], help='component for --pth_path_2; required if --pth_path_2 is set, and must differ from --component')
    parser.add_argument('--sigma_min_2', type=float, default=None, help='sigma_min for --pth_path_2, if it was trained with a different value than --sigma_min; defaults to --sigma_min when unset')
    parser.add_argument('--colored_noise', action='store_true', help='shape source noise spectrum to match component (low-pass for trend, high-pass for periodic); must match training')
    parser.add_argument('--noise_kernel_size', type=int, default=None, help='cutoff for --colored_noise, independent from --component_kernel_size; must match training when set')
    parser.add_argument('--noise_kernel_size_2', type=int, default=None, help='noise_kernel_size for --pth_path_2, if it was trained with a different value than --noise_kernel_size; defaults to --noise_kernel_size when unset')
    # Inference
    parser.add_argument('--shots', type=int, default=10, help='number of shots for multi-shot ensemble')
    parser.add_argument('--batch_size', type=int, default=32, help='number of signals processed per GPU batch')
    opt = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = opt.gpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build config dicts expected by FlowMatching and dataloader (both use dict-style access)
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
        'self_correct': opt.self_correct,
        'component': opt.component,
        'component_kernel_size': opt.component_kernel_size,
        'use_itf': opt.use_itf,
        'parameterization': opt.parameterization,
        't_eps': opt.t_eps,
        'colored_noise': opt.colored_noise,
    }
    if opt.noise_kernel_size is not None:
        diff_cfg['noise_kernel_size'] = opt.noise_kernel_size

    if opt.pth_path_2 is not None:
        assert opt.component_2 is not None, "--component_2 is required when --pth_path_2 is set"
        assert opt.component_2 != opt.component, "--component_2 must differ from --component (trend+periodic, not the same component twice)"

    ### set network(s) ###
    model = _load_flow_matching_model(opt.pth_path, opt.feats, diff_cfg, device)

    model_2 = None
    if opt.pth_path_2 is not None:
        diff_cfg_2 = {**diff_cfg, 'component': opt.component_2}
        if opt.sigma_min_2 is not None:
            diff_cfg_2['sigma_min'] = opt.sigma_min_2
        if opt.noise_kernel_size_2 is not None:
            diff_cfg_2['noise_kernel_size'] = opt.noise_kernel_size_2
        model_2 = _load_flow_matching_model(opt.pth_path_2, opt.feats, diff_cfg_2, device)

    ### save_path ###
    save_path = opt.save_path
    os.makedirs(save_path, exist_ok=True)

    # pass
    existing_files = set()
    for file in os.scandir(save_path):
        if file.name.endswith("_sr.npy"):
            existing_files.add(file.name[:-7])  # remove "_sr.npy"

    print(f"Found {len(existing_files)} existing SR files")

    mode = opt.mode
    test_indexes = get_dataset_filelist(train_cfg, mode=mode)
    if mode == "ptbxl" or mode == "cpsc" or mode == "chapman":
        test_dataset_inst = test_dataset(test_indexes, train_cfg, mode)
    elif mode == "test_clean" or mode == "test_ecg" or "test_cpsc":
        test_dataset_inst = ecg_test_dataset(test_indexes, train_cfg)
    test_loader = torch.utils.data.DataLoader(test_dataset_inst, batch_size=opt.batch_size, shuffle=False, num_workers=4)

    skip_count = 0
    run_count = 0
    shots = opt.shots
    for cond, _, names in tqdm(test_loader, desc='Inference', unit=' batch'):
        keep_idx = [i for i, name in enumerate(names) if name not in existing_files]
        skip_count += len(names) - len(keep_idx)
        if not keep_idx:
            continue

        cond_batch = cond[keep_idx].to(device)
        with torch.no_grad():
            output = 0
            for _ in range(shots):
                pred = model.denoising(cond_batch)
                if model_2 is not None:
                    pred = pred + model_2.denoising(cond_batch)
                output += pred
            output /= shots

        output = torch.transpose(output, 1, 2).to(torch.float64).cpu().detach().numpy()  # (B, L, C)

        for i, idx in enumerate(keep_idx):
            name = names[idx]
            np.save(os.path.join(save_path, name + '_sr.npy'), output[i])
            existing_files.add(name)
            run_count += 1
    print('Finish inference process.')
    print(f'New running: {run_count}')
    print(f'Existing skipped: {skip_count}')
