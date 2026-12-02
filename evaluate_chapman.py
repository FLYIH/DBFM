import os, csv, argparse
import numpy as np
import torch
import torch.nn.functional as F
import wfdb
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm
from utils.dataloader import butter_bandpass_filter
import neurokit2 as nk
import matplotlib.pyplot as plt
from wfdb import processing

def calculate_snr(gt_signal, pred_signal):
    noise = gt_signal - pred_signal
    signal_power = np.sum(gt_signal**2)
    noise_power = np.sum(noise**2)
    snr = 10 * np.log10(signal_power/noise_power)
    return snr

def calculate_psnr(gt_signal, pred_signal):
    mse = np.mean((gt_signal - pred_signal)**2) + 1e-10
    max_signal = np.max(gt_signal)
    psnr = 10 * np.log10((max_signal**2)/mse)
    return psnr

def calculate_mse(gt_signal, pred_signal):
    mse = np.mean((pred_signal-gt_signal)**2) + 1e-10
    return mse

def calculate_cosine_similarity(s, g):
    return np.dot(s, g) / (np.linalg.norm(s) * np.linalg.norm(g) + 1e-10)

def calculate_mad(s, g):
    return np.max(np.abs(s - g))

def mean_std(x):
    x = np.asarray(x, dtype=float)
    return float(x.mean()), float(x.std(ddof=1))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gt', type=str, default='./dataset_index/test.txt')
    parser.add_argument('--pd', type=str, default='./sr_signal/')
    parser.add_argument('--save', type=str, default='./evaluation_results/result.txt')
    parser.add_argument('--out_csv', type=str, default='./DBFM_chapman.csv', help='per-sample metrics output')
    args = parser.parse_args()
    ### path of testing signals and ground truth ###
    gt_index = args.gt
    pd_path = args.pd
    save_path = args.save
    out_csv = args.out_csv
    ###############################################
    
    ### find image with 'png' image and sorting ###
    import re
    _id_pat = re.compile(r'(\d+)')

    def id_from_gt(p):
        # e.g., "/.../data/123" -> "123"
        base = os.path.basename(p)
        m = _id_pat.search(base)
        return m.group(1) if m else base

    def id_from_pred(fn):
        # e.g., "123_sr.npy" -> "123"
        m = _id_pat.search(fn)
        return m.group(1) if m else os.path.splitext(fn)[0]

    with open(gt_index, 'r', encoding='utf-8') as fi:
        gt_name = [x for x in fi.read().split('\n') if len(x) > 0]

    pred_files = [x for x in os.listdir(pd_path) if x.endswith('_sr.npy')]

    gt_map  = {id_from_gt(p): p for p in gt_name}
    pd_map  = {id_from_pred(fn): os.path.join(pd_path, fn) for fn in pred_files}

    common_ids = sorted(set(gt_map) & set(pd_map), key=lambda x: int(x) if x.isdigit() else x)
    assert len(common_ids) > 0, 'No overlapping IDs between ground truth list and predictions!'

    pairs = [(gt_map[i], pd_map[i]) for i in common_ids]

    gt_num = pd_num = len(pairs)
    valid_cnt = 0
    skipped = 0
    ################################################
    average_mse   = 0
    average_rmse  = 0
    average_ssim  = 0
    average_snr   = 0
    average_psnr  = 0
    average_cos   = 0
    average_mad   = 0

    mse_list = []
    rmse_list = []
    ssim_list = []
    snr_list = []
    psnr_list = []
    cos_list = []
    mad_list = []
    rows = []

    ### calculate the average of dice, recall, precision value of all testing images ###
    for gt_path, pred_path in tqdm(pairs, desc='Evaluation', unit=' signal'):
        gt_sig, _ = wfdb.rdsamp(gt_path)
        gt_sig = butter_bandpass_filter(data=gt_sig, lowcut=1, highcut=45, fs=500, order=2)
        pd_sig = np.load(pred_path)

        ori_pd_sig = pd_sig.copy()
        if ori_pd_sig.shape[0] != 5000 and ori_pd_sig.shape[1] == 5000:
            ori_pd_sig = ori_pd_sig.T

        gt_sig, pd_sig = gt_sig.flatten(), pd_sig.flatten()

        if len(gt_sig) == 0 or len(pd_sig) == 0:
            print(f"[Empty Signal] {gt_path} or {pred_path} is empty. Skipping.")
            skipped += 1
            continue

        if np.isnan(gt_sig).any() or np.isnan(pd_sig).any():
            print(f"[NaN Found] in {gt_path} or {pred_path}, skipping.")
            skipped += 1
            continue

        if gt_sig.max() == gt_sig.min():
            print(f"[SSIM Warning] Constant GT signal at {gt_path}, skipping.")
            skipped += 1
            continue

        # for debug
        min_len = min(len(gt_sig), len(pd_sig))
        gt_sig = gt_sig[:min_len]
        pd_sig = pd_sig[:min_len]
        assert len(gt_sig) == len(pd_sig), f'The lengths between ground truth and predicted signals do not match!!!'
    
        mse_score = calculate_mse(gt_sig, pd_sig)
        rmse_score = calculate_mse(gt_sig, pd_sig) ** 0.5
        ssim_score = ssim(gt_sig, pd_sig, data_range=gt_sig.max()-gt_sig.min())
        snr_score = calculate_snr(gt_sig, pd_sig)
        psnr_score = calculate_psnr(gt_sig, pd_sig)
        cos_score = calculate_cosine_similarity(gt_sig, pd_sig)
        mad_score = calculate_mad(gt_sig, pd_sig)
        
        average_mse += mse_score
        average_rmse += rmse_score
        average_ssim += ssim_score
        average_snr += snr_score
        average_psnr += psnr_score
        average_cos += cos_score
        average_mad += mad_score

        mse_list.append(mse_score)
        rmse_list.append(rmse_score)
        ssim_list.append(ssim_score)
        snr_list.append(snr_score)
        psnr_list.append(psnr_score)
        cos_list.append(cos_score)
        mad_list.append(mad_score)
        valid_cnt += 1

        rows.append({
            "id": id_from_gt(gt_path),
            "MSE": mse_score, "RMSE": rmse_score, "SSIM": ssim_score,
            "SNR": snr_score, "PSNR": psnr_score, "COS": cos_score, "MAD": mad_score
        })

    print(f"valid={valid_cnt}, skipped={skipped}, total={len(pairs)}")
    ### record three value in five txt files ###
    average_mse  /= valid_cnt
    average_rmse /= valid_cnt
    average_ssim /= valid_cnt
    average_snr /= valid_cnt
    average_psnr /= valid_cnt
    average_cos /= valid_cnt
    average_mad /= valid_cnt

    metrics = {
        "MSE": mean_std(mse_list),
        "RMSE": mean_std(rmse_list),
        "SSIM": mean_std(ssim_list),
        "SNR": mean_std(snr_list),
        "PSNR": mean_std(psnr_list),
        "COS": mean_std(cos_list),
        "MAD": mean_std(mad_list),
    }

    for k, (m, s) in metrics.items():
        print(f"{k}: mean={m:.6f}±{s:.6f}")

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    with open(save_path, "a", encoding="utf-8") as f:
        for k, (m, s) in metrics.items():
            f.write(f"{k}: {m:.6f} ± {s:.6f}\n")
    print(f"[Saved] {save_path}")

    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "MSE", "RMSE", "SSIM", "SNR", "PSNR", "COS", "MAD"])
        w.writeheader()
        w.writerows(rows)
    print(f"[Saved] {out_csv}")