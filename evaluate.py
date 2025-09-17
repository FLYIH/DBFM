import os, csv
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

if __name__ == '__main__':
    ### path of testing signals and ground truth ###
    gt_index = './dataset_index/test.txt'
    pd_path = './sr_signal/'
    out_csv = './DiSRECG.csv'
    ###############################################
    
    ### find image with 'png' image and sorting ###
    with open(gt_index, 'r', encoding='utf-8') as fi:
        gt_name = [x for x in fi.read().split('\n') if len(x) > 0]
    pd_name = [_ for _ in os.listdir(pd_path) if _.endswith('_sr.npy')]
    gt_name.sort()
    pd_name.sort()
    
    gt_num = len(gt_name)
    pd_num = len(pd_name)
    assert gt_num == pd_num, f'The numbers of predicted images and ground truth signals do not match!!!'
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
    for i, name in enumerate(tqdm(gt_name, 'Evaluation', unit=' signal')):
        gt_sig, _ = wfdb.rdsamp(name)
        gt_sig = butter_bandpass_filter(data=gt_sig, lowcut=1, highcut=45, fs=500, order=2)
        pd_sig = np.load(os.path.join(pd_path, pd_name[i]))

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

        sample_id = os.path.splitext(pd_name[i])[0].replace('_sr', '')  # 例：xxx_sr.npy → xxx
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

    
    for k, (m, s) in metrics.items():
        print(f"{k}: mean={m:.6f}, std={s:.6f}")