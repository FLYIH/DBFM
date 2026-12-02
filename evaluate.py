import os, csv, argparse
import numpy as np
import torch
import torch.nn.functional as F
import wfdb
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm
from utils.dataloader import butter_bandpass_filter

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

def candidate_ids(gt_path):
    """Candidate ids a *_sr.npy could be saved under, most likely first.
    Different inference runs have named PTB-XL outputs both with the original
    zero-padded record id ("00009") and with the zero-stripped one that
    dataloader.py's test_dataset currently produces ("9"), so try both.
    """
    raw = gt_path.split('/')[-1]
    if '_' in raw:  # PTB-XL: "00009_hr"
        padded = raw.split('_')[0]
        stripped = str(int(padded))
        return [stripped, padded] if stripped != padded else [stripped]
    return [raw]  # CPSC "A0486", Chapman "JS00029" kept as-is

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gt_index', type=str, default='./dataset_index/test.txt')
    parser.add_argument('--pd_path', type=str, default='./sr_signal/')
    parser.add_argument('--out_csv', type=str, default='./DBFM.csv', help='per-sample metrics output')
    args = parser.parse_args()

    ### path of testing signals and ground truth ###
    gt_index = args.gt_index
    pd_path = args.pd_path
    out_csv = args.out_csv
    ###############################################
    
    ### find ground truth entries and match each to its prediction by id ###
    with open(gt_index, 'r', encoding='utf-8') as fi:
        gt_name = [x for x in fi.read().split('\n') if len(x) > 0]
    gt_name.sort()
    ################################################

    average_mse   = 0
    average_rmse  = 0
    average_ssim  = 0
    average_snr   = 0
    average_psnr  = 0
    average_cos   = 0
    average_mad   = 0

    mse_list, rmse_list, ssim_list = [], [], []
    snr_list, psnr_list, cos_list, mad_list = [], [], [], []
    rows = []
    missing = []
    for name in tqdm(gt_name, 'Evaluation', unit=' signal'):
        ids = candidate_ids(name)
        pd_file = next((os.path.join(pd_path, f'{cid}_sr.npy') for cid in ids
                         if os.path.exists(os.path.join(pd_path, f'{cid}_sr.npy'))), None)
        sample_id = ids[0]
        if pd_file is None:
            missing.append(sample_id)
            continue

        gt_sig, _ = wfdb.rdsamp(name)
        gt_sig = butter_bandpass_filter(data=gt_sig, lowcut=1, highcut=45, fs=500, order=2)
        pd_sig = np.load(pd_file)

        gt_sig = gt_sig.flatten()
        pd_sig = pd_sig.flatten()
        L = min(len(gt_sig), len(pd_sig))
        gt_sig = gt_sig[:L]
        pd_sig = pd_sig[:L]

        mse  = calculate_mse(gt_sig, pd_sig)
        rmse = np.sqrt(mse)
        ssim_val = ssim(gt_sig, pd_sig, data_range=gt_sig.max() - gt_sig.min())
        snr  = calculate_snr(gt_sig, pd_sig)
        psnr = calculate_psnr(gt_sig, pd_sig)
        cos  = calculate_cosine_similarity(gt_sig, pd_sig)
        mad  = calculate_mad(gt_sig, pd_sig)

        mse_list.append(mse);   rmse_list.append(rmse)
        ssim_list.append(ssim_val); snr_list.append(snr)
        psnr_list.append(psnr); cos_list.append(cos)
        mad_list.append(mad)

        rows.append({
            "id": sample_id,
            "MSE": mse, "RMSE": rmse, "SSIM": ssim_val,
            "SNR": snr, "PSNR": psnr, "COS": cos, "MAD": mad
        })

    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id","MSE","RMSE","SSIM","SNR","PSNR","COS","MAD"])
        w.writeheader()
        w.writerows(rows)

    metrics = {
        "MSE":  mean_std(mse_list),
        "RMSE": mean_std(rmse_list),
        "SSIM": mean_std(ssim_list),
        "SNR":  mean_std(snr_list),
        "PSNR": mean_std(psnr_list),
        "COS":  mean_std(cos_list),
        "MAD":  mean_std(mad_list),
    }

    if missing:
        print(f"Warning: {len(missing)}/{len(gt_name)} ground-truth samples had no matching prediction, skipped: {missing[:20]}{' ...' if len(missing) > 20 else ''}")
    print(f"Evaluated {len(rows)}/{len(gt_name)} samples")

    for k, (m, s) in metrics.items():
        print(f"{k}: {m:.6f}±{s:.6f}")