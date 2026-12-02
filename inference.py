import os, argparse
import yaml
import torch
import numpy as np
from model.main_model import FlowMatching
from model.denoising_model_small import ConditionalModel
from utils.dataloader import test_dataset, get_dataset_filelist, ecg_test_dataset
from tqdm import tqdm
import wfdb

with open("config/base.yaml", "r") as f:
    CONFIG = yaml.safe_load(f)
TRAIN_CFG = CONFIG["train"]

def _load_flow_matching_model(pth_path, diff_cfg, device):
    base_model = ConditionalModel(TRAIN_CFG['feats']).to(device)
    model = FlowMatching(base_model, {'diffusion': diff_cfg}, device)
    model.load_state_dict(torch.load(pth_path))
    model.to(device).eval()
    return model

if __name__ == '__main__':
    # Defaults reproduce DBFM: low-band (trend) + high-band (periodic) branches,
    # one Euler step each, single shot. Data paths come from config/base.yaml.
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=str, default='0', help='CUDA_VISIBLE_DEVICES')
    parser.add_argument('--mode', type=str, default='ptbxl', choices=['ptbxl', 'test_ecg'], help='evaluation set: "ptbxl" = PTB-XL test fold (fold 10), "test_ecg" = Chapman-Shaoxing (no noise injection)')
    parser.add_argument('--save_path', type=str, default='./sr_signal/', help='output directory for *_sr.npy files')
    # Low-band (trend) branch
    parser.add_argument('--pth_path', type=str, default='./model_pth/DBFM_trend.pth', help='checkpoint of the first branch')
    parser.add_argument('--component', type=str, default='trend', choices=['none', 'trend', 'periodic'], help='component of the first branch')
    parser.add_argument('--sigma_min', type=float, default=0.05, help='source noise scale of the first branch (must match training)')
    # High-band (periodic) branch
    parser.add_argument('--pth_path_2', type=str, default='./model_pth/DBFM_periodic.pth', help='checkpoint of the second branch, summed with the first; pass "none" for a single-branch model')
    parser.add_argument('--component_2', type=str, default='periodic', choices=['none', 'trend', 'periodic'], help='component of the second branch; must differ from --component')
    parser.add_argument('--sigma_min_2', type=float, default=0.2, help='source noise scale of the second branch (must match training)')
    parser.add_argument('--component_kernel_size', type=int, default=CONFIG['diffusion']['component_kernel_size'], help='moving-average window for the trend/periodic split (must match training)')
    # Sampling
    parser.add_argument('--num_steps', type=int, default=1, help='Euler ODE steps per branch')
    parser.add_argument('--shots', type=int, default=1, help='number of samples averaged per signal')
    parser.add_argument('--batch_size', type=int, default=32, help='number of signals processed per GPU batch')
    opt = parser.parse_args()
    if opt.pth_path_2 is not None and opt.pth_path_2.lower() == 'none':
        opt.pth_path_2 = None

    os.environ['CUDA_VISIBLE_DEVICES'] = opt.gpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build config dicts expected by FlowMatching and dataloader (both use dict-style access)
    train_cfg = {**TRAIN_CFG, 'mode': opt.mode}
    diff_cfg = {
        'num_steps': opt.num_steps,
        'sigma_min': opt.sigma_min,
        'component': opt.component,
        'component_kernel_size': opt.component_kernel_size,
    }

    if opt.pth_path_2 is not None:
        assert opt.component_2 is not None, "--component_2 is required when --pth_path_2 is set"
        assert opt.component_2 != opt.component, "--component_2 must differ from --component (trend+periodic, not the same component twice)"

    ### set network(s) ###
    model = _load_flow_matching_model(opt.pth_path, diff_cfg, device)

    model_2 = None
    if opt.pth_path_2 is not None:
        diff_cfg_2 = {**diff_cfg, 'component': opt.component_2}
        if opt.sigma_min_2 is not None:
            diff_cfg_2['sigma_min'] = opt.sigma_min_2
        model_2 = _load_flow_matching_model(opt.pth_path_2, diff_cfg_2, device)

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
    if mode == "ptbxl":
        test_dataset_inst = test_dataset(test_indexes, train_cfg, mode)
    else:  # test_ecg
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
