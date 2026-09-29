import os
import torch
import torch.utils.data as data
import numpy as np
import random as rd
import pandas as pd
import wfdb
from scipy.signal import resample
from scipy.interpolate import interp1d
import scipy.signal as signal
from copy import deepcopy
import h5py
from scipy.signal import resample_poly
rd.seed(0)

def linear_interpolate(signal, target_len):

    orig_len = signal.shape[0]
    x_old = np.linspace(0, 1, orig_len)
    x_new = np.linspace(0, 1, target_len)
    interpolated = np.zeros((target_len, signal.shape[1]), dtype=np.float32)

    for i in range(signal.shape[1]):
        f = interp1d(x_old, signal[:, i], kind='linear')
        interpolated[:, i] = f(x_new)

    return interpolated

class PTB_XLDataset(data.Dataset):
    """
    dataloader for audio SR tasks
    """
    def __init__(self, training_indexes, opt):
        self.signals = training_indexes
        self.target_len = opt['signal_length']
        self.down_sample = opt['downsample_rate']
        self.sample_rate = opt.get('sample_rate', 500)
        self.lr_len = 5000 // self.down_sample
        self.mix_csv = pd.read_csv(opt['noise_dir']+'info.csv')
        # Get the filename column in info.csv as a list
        self.csv_filename = self.mix_csv.filename.to_list()
        # Initialize the self.noise dictionary with three noise arrays
        self.noise = {}
        noise_type = ['bw', 'em', 'ma']
        for noise in noise_type:
            noise_path = opt['noise_dir'] + noise
            noise_wave, _ = wfdb.rdsamp(noise_path)
            noise_wave = np.array(noise_wave, dtype=np.float32)
            # resample the noise from 360Hz to the raw ECG sample rate,
            # since noise is now added on the full-resolution signal
            resampled_len = (noise_wave.shape[0] * self.sample_rate) // 360
            noise_wave = resample(noise_wave, resampled_len, axis=0)
            self.noise[noise] = noise_wave
        self.size = len(self.signals)

    def __getitem__(self, index):
        # Get only the number of signal and produce index
        filename = self.signals[index].split('/')[-1].split('_')[0]
        index_filename = self.csv_filename.index(int(filename))
        # Get noise type, noise channel, noise SNR from info.csv
        lr_noise_type = self.mix_csv.noise_type.to_list()[index_filename]
        noise_ch = self.mix_csv.noise_channel.to_list()[index_filename]
        noise_snr = self.mix_csv.SNR.to_list()[index_filename]
        # Read 500Hz HR signals
        hr_signal, meta = wfdb.rdsamp(self.signals[index])
        hr_signal = np.array(hr_signal, dtype=np.float32)

        # adjust the length of signal to 5000 sampling points
        if hr_signal.shape[0] < self.target_len:
            hr_signal = np.pad(hr_signal, (0, (self.target_len-hr_signal.shape[0])), 'constant', constant_values=(0))
        elif hr_signal.shape[0] > self.target_len:
            hr_signal = hr_signal[:self.target_len,:]
        assert hr_signal.shape[0] == self.target_len

        # 1. normalize (z-score)
        mean = hr_signal.mean(axis=0, keepdims=True)
        std = hr_signal.std(axis=0, keepdims=True) + 1e-8
        hr_signal = (hr_signal - mean) / std

        # 2. bandpass filter
        hr_signal = butter_bandpass_filter(data=hr_signal, lowcut=1, highcut=45, fs=self.sample_rate, order=2)

        # target: clean, normalized, filtered full-resolution signal
        target_signal = hr_signal

        # 3. add noise (on the full-resolution signal)
        ns_signal = deepcopy(hr_signal)
        if lr_noise_type != 'norm':
            noise_arr = self.noise[lr_noise_type]
            start = rd.randint(0, noise_arr.shape[0]-self.target_len)
            noise_segment = noise_arr[start:start+self.target_len]

            # add noise
            # Load channel of noise added to the signal
            for i in range(12):
                y_clean_pw = np.dot(hr_signal[:, i] ,hr_signal[:, i])
                y_noise_pw = np.dot(noise_segment[:, noise_ch], noise_segment[:, noise_ch])
                scalar = np.sqrt(y_clean_pw/((10.0**(noise_snr/10.0))*y_noise_pw))
                noise = scalar * noise_segment[:, noise_ch]
                ns_signal[:, i] = hr_signal[:, i] + noise

        # 4. downsample
        ds_signal = ns_signal[::self.down_sample]
        assert ds_signal.shape[0] == ns_signal.shape[0] // self.down_sample, f'Downsampled signal does not match the downsampling result!!!'

        # 5. linear interpolate back to target_len
        interp_signal = linear_interpolate(ds_signal, self.target_len)

        cond = torch.transpose(torch.FloatTensor(interp_signal), 0, 1)  # (12, 5000)
        target = torch.transpose(torch.FloatTensor(target_signal), 0, 1)     # (12, 5000)

        return cond, target

    def __len__(self):
        return self.size


def get_loader(training_indexes, opt, shuffle=True, num_workers=12, pin_memory=True):

    dataset = PTB_XLDataset(training_indexes, opt)
    data_loader = data.DataLoader(dataset=dataset,
                                  batch_size=opt['batch_size'],
                                  shuffle=shuffle,
                                  num_workers=num_workers,
                                  pin_memory=pin_memory)
    return data_loader

class test_dataset:
    def __init__(self, validation_indexes, opt, mode):
        self.signals = validation_indexes
        self.target_len = opt['signal_length']
        self.down_sample = opt['downsample_rate']
        self.sample_rate = opt.get('sample_rate', 500)
        csv_name = 'info.csv' if mode == 'train' else f'info_{mode}.csv'
        self.mix_csv = pd.read_csv(opt['noise_dir']+csv_name)
        # Get the filename column in info.csv as a list
        self.csv_filename = self.mix_csv.filename.to_list()
        # Initialize the self.noise dictionary with three noise arrays
        self.noise = {}
        noise_type = ['bw', 'em', 'ma']
        for noise in noise_type:
            noise_path = opt['noise_dir'] + noise
            noise_wave, _ = wfdb.rdsamp(noise_path)
            noise_wave = np.array(noise_wave, dtype=np.float32)
            # resample the noise from 360Hz to the raw ECG sample rate,
            # since noise is now added on the full-resolution signal
            resampled_len = (noise_wave.shape[0] * self.sample_rate) // 360
            noise_wave = resample(noise_wave, resampled_len, axis=0)
            self.noise[noise] = noise_wave
        self.size = len(self.signals)
        self.index = 0
    def __len__(self):
        return len(self.signals)
    def __getitem__(self, index):
        raw = self.signals[index].split('/')[-1]  # "00009_hr" or "A0486" or "JS00029"

        if '_' in raw:          # PTB-XL
            filename = str(int(raw.split('_')[0]))           # 9
        elif raw.startswith('A'):  # CPSC
            filename = raw                              # "A0486"
        elif raw.startswith('JS'):  # Chapman
            filename = raw                              # "JS00029"

        lookup = int(filename) if filename.isdigit() else filename
        index_filename = self.csv_filename.index(lookup)

        lr_noise_type = self.mix_csv.noise_type.to_list()[index_filename]
        noise_ch = self.mix_csv.noise_channel.to_list()[index_filename]
        noise_snr = self.mix_csv.SNR.to_list()[index_filename]

        # Read 500Hz HR signals
        hr_signal, _ = wfdb.rdsamp(self.signals[index])
        hr_signal = np.array(hr_signal, dtype=np.float32)

        # adjust to 5000
        if hr_signal.shape[0] < self.target_len:
            hr_signal = np.pad(hr_signal, (0, (self.target_len - hr_signal.shape[0])), 'constant')
        elif hr_signal.shape[0] > self.target_len:
            hr_signal = hr_signal[:self.target_len, :]
        assert hr_signal.shape[0] == self.target_len

        # 1. normalize (z-score)
        mean = hr_signal.mean(axis=0, keepdims=True)
        std = hr_signal.std(axis=0, keepdims=True) + 1e-8
        hr_signal = (hr_signal - mean) / std

        # 2. bandpass filter
        hr_signal = butter_bandpass_filter(data=hr_signal, lowcut=1, highcut=45, fs=self.sample_rate, order=2)

        # target: clean, normalized, filtered full-resolution signal
        target_signal = hr_signal

        # 3. add noise (on the full-resolution signal)
        ns_signal = deepcopy(hr_signal)
        if lr_noise_type != 'norm':
            noise_arr = self.noise[lr_noise_type]
            start = rd.randint(0, noise_arr.shape[0] - self.target_len)
            noise_segment = noise_arr[start:start + self.target_len]
            for i in range(12):
                y_clean_pw = np.dot(hr_signal[:, i], hr_signal[:, i])
                y_noise_pw = np.dot(noise_segment[:, noise_ch], noise_segment[:, noise_ch])
                scalar = np.sqrt(y_clean_pw / ((10.0 ** (noise_snr / 10.0)) * y_noise_pw))
                noise = scalar * noise_segment[:, noise_ch]
                ns_signal[:, i] = hr_signal[:, i] + noise

        # 4. downsample
        ds_signal = ns_signal[::self.down_sample]
        assert ds_signal.shape[0] == ns_signal.shape[0] // self.down_sample

        # 5. linear interpolate back to target_len
        interp_signal = linear_interpolate(ds_signal, self.target_len)

        cond = torch.transpose(torch.FloatTensor(interp_signal), 0, 1)  # (12, 5000)
        target = torch.transpose(torch.FloatTensor(target_signal), 0, 1)    # (12, 5000)

        return cond, target, filename

class ecg_test_dataset:
    def __init__(self, validation_indexes, opt):
        self.signals = validation_indexes
        self.target_len = opt['signal_length']
        self.down_sample = opt['downsample_rate']
        self.sample_rate = opt.get('sample_rate', 500)

    def __len__(self):
        return len(self.signals)
    def __getitem__(self, index):
        filename = self.signals[index].split('/')[-1].split('_')[0]

        # Read 500Hz HR signals
        try:
            hr_signal, _ = wfdb.rdsamp(self.signals[index])
        except Exception as e:
            dummy = np.zeros((12, self.target_len), dtype=np.float32)
            return dummy, dummy, "invalid"
        hr_signal = np.array(hr_signal, dtype=np.float32)

        # adjust to 5000
        if hr_signal.shape[0] < self.target_len:
            hr_signal = np.pad(hr_signal, (0, (self.target_len - hr_signal.shape[0])), 'constant')
        elif hr_signal.shape[0] > self.target_len:
            hr_signal = hr_signal[:self.target_len, :]
        assert hr_signal.shape[0] == self.target_len

        # 1. normalize (z-score)
        mean = hr_signal.mean(axis=0, keepdims=True)
        std = hr_signal.std(axis=0, keepdims=True) + 1e-8
        hr_signal = (hr_signal - mean) / std

        # 2. bandpass filter
        hr_signal = butter_bandpass_filter(data=hr_signal, lowcut=1, highcut=45, fs=self.sample_rate, order=2)

        # 3. downsample (real noisy ECG, no synthetic noise step)
        ds_signal = hr_signal[::self.down_sample]
        assert ds_signal.shape[0] == hr_signal.shape[0] // self.down_sample

        # 4. linear interpolate back to target_len
        interp_signal = linear_interpolate(ds_signal, self.target_len)

        cond = torch.transpose(torch.FloatTensor(interp_signal), 0, 1)[:12]  # (12, 5000)
        target = torch.transpose(torch.FloatTensor(hr_signal), 0, 1)[:12]    # (12, 5000)

        return cond, target, filename

class test_CODE_dataset:
    def __init__(self, h5_path, opt, first_exams_df):
        self.h5_path = h5_path
        with h5py.File(self.h5_path, 'r') as f:
            all_exam_ids = np.array(f['exam_id'])

        # only the first exam part
        basename = os.path.basename(h5_path)
        valid_ids = set(
            first_exams_df[first_exams_df['trace_file'] == basename]['exam_id'].values
        )
        self.indices = [i for i, eid in enumerate(all_exam_ids) if eid in valid_ids]
        self.exam_ids = [all_exam_ids[i] for i in self.indices]
        # end

        self.src_fs = 400
        self.hr_fs = 500
        self.downsample_rate = opt['downsample_rate']

        self.index = 0
        # self.size = self.tracings.shape[0]
        self.size = len(self.indices)

        self.hr_len = 5000
        self.lr_len = 5000 // self.downsample_rate

    def __len__(self):
        return self.size

    def center_crop_or_pad(self, x, target_len):
        T = x.shape[0]

        if T > target_len:
            start = (T - target_len) // 2
            return x[start:start + target_len]

        if T < target_len:
            diff = target_len - T
            left = diff // 2
            right = diff - left
            return np.pad(x, ((left, right), (0, 0)), mode='constant')

        return x

    def __getitem__(self, index):
        hdf5_idx = self.indices[index]
        exam_id = self.exam_ids[index]
        with h5py.File(self.h5_path, 'r') as f:
            sig = np.array(f['tracings'][hdf5_idx], dtype=np.float32)

        # 建議先確認 shape
        if sig.ndim != 2:
            raise ValueError(f"Unexpected signal shape: {sig.shape}")
        if sig.shape[1] != 12 and sig.shape[0] == 12:
            sig = sig.T

        sig = butter_bandpass_filter(sig, lowcut=1, highcut=45, fs=self.src_fs, order=2)

        # 400 -> 500
        hr_signal = resample_poly(sig, up=5, down=4, axis=0)   # (5120, 12)
        hr_signal = self.center_crop_or_pad(hr_signal, self.hr_len)  # (5000, 12)

        ds_signal = hr_signal[::self.downsample_rate]   # (500, 12) if rate=10
        # ds_signal = self.center_crop_or_pad(ds_signal, self.lr_len)

        interp_signal = linear_interpolate(ds_signal, self.hr_len)   # (5000, 12)

        cond_tensor = torch.transpose(torch.FloatTensor(interp_signal), 0, 1) # (1, 12, 5000)
        hr_tensor   = torch.transpose(torch.FloatTensor(hr_signal), 0, 1)      # (1, 12, 5000)

        return cond_tensor, hr_tensor, str(exam_id)

class test_CODE_noisy_dataset:
    def __init__(self, h5_path, opt, first_exams_df, noise_index_csv):
        self.h5_path = h5_path
        self.src_fs = 400
        self.hr_fs  = 500
        self.downsample_rate = opt['downsample_rate']
        self.hr_len = 5000
        self.lr_len = 5000 // self.downsample_rate

        # ── 讀 hdf5，篩出此 part 的 first exam ─────────────────────────────
        with h5py.File(self.h5_path, 'r') as f:
            all_exam_ids = np.array(f['exam_id'])

        basename = os.path.basename(h5_path)   # "exams_part0.hdf5"
        valid_ids = set(
            first_exams_df[first_exams_df['trace_file'] == basename]['exam_id'].values
        )
        self.indices  = [i for i, eid in enumerate(all_exam_ids) if eid in valid_ids]
        self.exam_ids = [all_exam_ids[i] for i in self.indices]
        self.size     = len(self.indices)

        # ── 讀 noise index CSV，只保留此 part 的資料 ────────────────────────
        noise_df = pd.read_csv(noise_index_csv)
        self.noise_df = noise_df[noise_df['trace_file'] == basename].set_index('exam_id')

        # ── 預載 NSTDB 噪聲 ─────────────────────────────────────────────────
        noise_dir  = opt['noise_dir']
        noise_types = ['bw', 'em', 'ma']
        self.noise = {}
        for nt in noise_types:
            noise_wave, _ = wfdb.rdsamp(os.path.join(noise_dir, nt))
            noise_wave = np.array(noise_wave, dtype=np.float32)
            # 360Hz → 350Hz（與其他 dataset 的降採樣方式保持一致）
            down_length = (noise_wave.shape[0] * 350) // 360
            noise_wave  = resample(noise_wave, down_length, axis=0)
            down_fs     = 350 // (self.lr_len // 10)
            self.noise[nt] = noise_wave[::down_fs]

        self.index = 0

    def __len__(self):
        return self.size

    def center_crop_or_pad(self, x, target_len):
        """兩端對稱 crop / pad，與 clean dataset 一致。"""
        T = x.shape[0]
        if T > target_len:
            start = (T - target_len) // 2
            return x[start:start + target_len]
        if T < target_len:
            diff  = target_len - T
            left  = diff // 2
            right = diff - left
            return np.pad(x, ((left, right), (0, 0)), mode='constant')
        return x

    def __getitem__(self, index):
        hdf5_idx = self.indices[index]
        exam_id  = int(self.exam_ids[index])

        # ── 讀原始訊號 ───────────────────────────────────────────────────────
        with h5py.File(self.h5_path, 'r') as f:
            sig = np.array(f['tracings'][hdf5_idx], dtype=np.float32)

        if sig.ndim != 2:
            raise ValueError(f"Unexpected signal shape: {sig.shape}")
        if sig.shape[1] != 12 and sig.shape[0] == 12:
            sig = sig.T

        sig = butter_bandpass_filter(sig, lowcut=1, highcut=45, fs=self.src_fs, order=2)

        # ── 400Hz → 500Hz → crop/pad 到 5000 點 ────────────────────────────
        hr_signal = resample_poly(sig, up=5, down=4, axis=0)        # (5120, 12)
        hr_signal = self.center_crop_or_pad(hr_signal, self.hr_len) # (5000, 12)

        # ── 降採樣 ───────────────────────────────────────────────────────────
        ds_signal = hr_signal[::self.downsample_rate]               # (500, 12) if rate=10

        # ── 查 noise 參數 ────────────────────────────────────────────────────
        if exam_id not in self.noise_df.index:
            raise KeyError(f"exam_id {exam_id} 不在 noise index CSV 中")

        noise_row  = self.noise_df.loc[exam_id]
        noise_type = noise_row['noise_type']       # "bw" / "ma" / "em"
        noise_ch   = int(noise_row['noise_channel'])
        noise_snr  = float(noise_row['SNR'])

        ns_signal = deepcopy(ds_signal)
        noise_arr = self.noise[noise_type]

        max_start = noise_arr.shape[0] - self.lr_len
        start     = rd.randint(0, max_start)
        noise_seg = noise_arr[start:start + self.lr_len]   # (lr_len, 2)

        for i in range(12):
            y_clean_pw = np.dot(ds_signal[:, i], ds_signal[:, i])       # Σxi²
            y_noise_pw = np.dot(noise_seg[:, noise_ch], noise_seg[:, noise_ch])  # Σni²
            scalar     = np.sqrt(y_clean_pw / ((10.0 ** (noise_snr / 10.0)) * y_noise_pw))
            ns_signal[:, i] = ds_signal[:, i] + scalar * noise_seg[:, noise_ch]

        # ── 轉 tensor ────────────────────────────────────────────────────────

        interp_signal = linear_interpolate(ns_signal, self.hr_len)   # (5000, 12)

        ns_tensor = torch.transpose(torch.FloatTensor(interp_signal), 0, 1)  # (12, lr_len)
        hr_tensor = torch.transpose(torch.FloatTensor(hr_signal), 0, 1)  # (12, 5000)

        return ns_tensor, hr_tensor, str(exam_id)


# Get index from 'train.txt', 'val.txt', and 'test.txt'
def get_dataset_filelist(opt, mode):
    def take_one_third(data_list):
        one_third_len = len(data_list) // 3
        return data_list[:one_third_len]
    if mode == 'train':
        with open(opt['input_training_file'], 'r', encoding='utf-8') as fi:
            training_indexes = [x for x in fi.read().split('\n') if len(x) > 0]
        with open(opt['input_validation_file'], 'r', encoding='utf-8') as fi:
            validation_indexes = [x for x in fi.read().split('\n') if len(x) > 0]
        
        return training_indexes, validation_indexes
    elif mode == 'test_clean' or mode == 'ptbxl':
        with open(opt['input_testing_file'], 'r', encoding='utf-8') as fi:
            testing_indexes = [x for x in fi.read().split('\n') if len(x) > 0]
        return testing_indexes
    elif mode == 'test_ecg' or mode == 'chapman':
        with open(opt['input_ecg_testing_file'], 'r', encoding='utf-8') as fi:
            testing_indexes = [x for x in fi.read().split('\n') if len(x) > 0]
        return testing_indexes
    elif mode == 'test_cpsc' or mode == 'cpsc':
        with open(opt['input_cpsc_testing_file'], 'r', encoding='utf-8') as fi:
            testing_indexes = [x for x in fi.read().split('\n') if len(x) > 0]
        return testing_indexes
    elif mode == 'test_code':
        with open(opt['input_code_testing_file'], 'r', encoding='utf-8') as fi:
            testing_indexes = [x for x in fi.read().split('\n') if len(x) > 0]
        return testing_indexes

def butter_bandpass_filter(data, lowcut, highcut, fs, order=2):
    nyquist = 0.5 * fs
    normal_low = lowcut / nyquist
    normal_high = highcut / nyquist
    b, a = signal.butter(order, [normal_low, normal_high], btype='band', analog=False)
    
    frame, channel = data.shape
    for c in range(channel):
        data[:, c] = signal.filtfilt(b, a, data[:, c])
    return data