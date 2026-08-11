import os
import wfdb
import numpy as np
from dataloader import test_dataset, get_dataset_filelist, butter_bandpass_filter
import argparse
import yaml
import matplotlib.pyplot as plt

path = "../config/base.yaml"
with open(path, "r") as f:
    config = yaml.safe_load(f)
opt = config["train"]
test_indexes = get_dataset_filelist(opt, mode=opt['mode'])
dataset = test_dataset(test_indexes, opt, opt['mode'])
sr_folder = '../sr_signal_resshift_trend_periodic/'
save_fig_folder = '../sr_figure/'
os.makedirs(save_fig_folder, exist_ok=True)


sr_files = [f for f in os.listdir(sr_folder) if f.endswith('_sr.npy')]
lead_names = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
    
for sr_file in sr_files:
    base_name = sr_file.replace('_sr.npy', '')

    gt_path_list = [p for p in dataset.signals if base_name in os.path.basename(p)]
    if len(gt_path_list) == 0:
        print(f'cannot find {base_name}  ground truth')
        continue
    gt_path = gt_path_list[0]

    gt_signal, _ = wfdb.rdsamp(gt_path)
    gt_signal = butter_bandpass_filter(data=gt_signal, lowcut=1, highcut=45, fs=500, order=2)

    sr_signal = np.load(os.path.join(sr_folder, sr_file))

    # Ensure the shapes match
    gt_signal = gt_signal[:sr_signal.shape[0], :]  

    fs = 500
    t = np.linspace(0, gt_signal.shape[0]/fs, gt_signal.shape[0])

    fig, axes = plt.subplots(12, 1, figsize=(12, 18), sharex=True)
    for i in range(12):
        axes[i].plot(t, gt_signal[:, i], label='GT', color='black', alpha=0.6)
        axes[i].plot(t, sr_signal[:, i], label='SR', color='red', alpha=0.7)
        axes[i].set_ylabel(lead_names[i])
        axes[i].legend(loc='upper right')
        axes[i].grid(True, linestyle='--')

    axes[-1].set_xlabel('Time (s)')
    plt.suptitle(f'ECG Comparison: {base_name}', fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(os.path.join(save_fig_folder, base_name + '_compare_12leads.png'))
    plt.close()

print(f'finished：{save_fig_folder}')