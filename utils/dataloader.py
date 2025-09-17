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
            #downsample the noise from 360Hz to 50Hz
            down_length = (noise_wave.shape[0]*350) // 360
            noise_wave = resample(noise_wave, down_length, axis=0)
            down_fs = 350 // 50
            noise_down = noise_wave[::down_fs]
            self.noise[noise] = noise_down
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
        hr_signal = butter_bandpass_filter(data=hr_signal, lowcut=1, highcut=45, fs=500, order=2)
        
        # adjust the length of signal to 5000 sampling points
        if hr_signal.shape[0] < self.target_len:
            hr_signal = np.pad(hr_signal, (0, (self.target_len-hr_signal.shape[0])), 'constant', constant_values=(0))
        elif hr_signal.shape[0] > self.target_len:
            hr_signal = hr_signal[:self.target_len,:]
        assert hr_signal.shape[0] == self.target_len

        # Down-sample the hr_signal to 50Hz
        ds_signal = hr_signal[::self.down_sample] # (500, 12)
        assert ds_signal.shape[0] == hr_signal.shape[0] // self.down_sample, f'Downsampled signal does not match the downsampling result!!!'
        
        #sample the noise segment start point
        ns_signal = deepcopy(ds_signal) # (500, 12)
        noise_len = self.target_len // self.down_sample
        if lr_noise_type != 'norm':
            if lr_noise_type == 'bw':
                start = rd.randint(0, self.noise['bw'].shape[0]-noise_len)
                noise_segment = self.noise['bw'][start:start+noise_len]
            elif lr_noise_type == 'em':
                start = rd.randint(0, self.noise['em'].shape[0]-noise_len)
                noise_segment = self.noise['em'][start:start+noise_len]
            elif lr_noise_type == 'ma':
                start = rd.randint(0, self.noise['ma'].shape[0]-noise_len)
                noise_segment = self.noise['ma'][start:start+noise_len]

            # add noise
            # Load channel of noise added to the signal
            for i in range(12):
                y_clean_pw = np.dot(ds_signal[:, i] ,ds_signal[:, i])
                y_noise_pw = np.dot(noise_segment[:, noise_ch], noise_segment[:, noise_ch])
                scalar = np.sqrt(y_clean_pw/((10.0**(noise_snr/10.0))*y_noise_pw))
                noise = scalar * noise_segment[:, noise_ch]
                y_noisy = ds_signal[:, i] + noise
                ns_signal[:, i] = y_noisy

        # data normalization
        # min_val = hr_signal.min(axis=0, keepdims=True)
        # max_val = hr_signal.max(axis=0, keepdims=True)
        # range_val = (max_val - min_val) + 1e-5

        # hr_signal = 2 * (hr_signal - min_val) / range_val - 1
        # ns_signal = 2 * (ns_signal - min_val) / range_val - 1

        # interp_signal = resample(ns_signal, self.target_len, axis=0) 
        interp_signal = linear_interpolate(ns_signal, self.target_len)

        cond = torch.transpose(torch.FloatTensor(interp_signal), 0, 1)  # (12, 5000)
        target = torch.transpose(torch.FloatTensor(hr_signal), 0, 1)     # (12, 5000)
        
        #return cond, target
        return cond, target

        #ns_signal = torch.transpose(torch.FloatTensor(ns_signal), 0, 1)
        #hr_signal = torch.transpose(torch.FloatTensor(hr_signal), 0, 1)

        #return ns_signal, hr_signal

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
    def __init__(self, validation_indexes, opt):
        self.signals = validation_indexes
        self.target_len = opt['signal_length']
        self.down_sample = opt['downsample_rate']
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
            #downsample the noise from 360Hz to 50Hz
            down_fs = (360//50)
            noise_down = noise_wave[::down_fs]
            self.noise[noise] = noise_down
        self.size = len(self.signals)
        self.index = 0
    def __len__(self):
        return len(self.signals)
    def __getitem__(self, index):
        filename = self.signals[index].split('/')[-1].split('_')[0]
        index_filename = self.csv_filename.index(int(filename))
        
        lr_noise_type = self.mix_csv.noise_type.to_list()[index_filename]
        noise_ch = self.mix_csv.noise_channel.to_list()[index_filename]
        noise_snr = self.mix_csv.SNR.to_list()[index_filename]

        # Read 500Hz HR signals
        hr_signal, _ = wfdb.rdsamp(self.signals[index])
        hr_signal = np.array(hr_signal, dtype=np.float32)
        hr_signal = butter_bandpass_filter(data=hr_signal, lowcut=1, highcut=45, fs=500, order=2)

        # adjust to 5000
        if hr_signal.shape[0] < self.target_len:
            hr_signal = np.pad(hr_signal, (0, (self.target_len - hr_signal.shape[0])), 'constant')
        elif hr_signal.shape[0] > self.target_len:
            hr_signal = hr_signal[:self.target_len, :]
        assert hr_signal.shape[0] == self.target_len

        # Down-sample to 50Hz
        ds_signal = hr_signal[::self.down_sample]
        assert ds_signal.shape[0] == hr_signal.shape[0] // self.down_sample

        # Add noise
        ns_signal = deepcopy(ds_signal)
        noise_len = self.target_len // self.down_sample
        if lr_noise_type != 'norm':
            start = rd.randint(0, self.noise[lr_noise_type].shape[0] - noise_len)
            noise_segment = self.noise[lr_noise_type][start:start + noise_len]
            for i in range(12):
                y_clean_pw = np.dot(ds_signal[:, i], ds_signal[:, i])
                y_noise_pw = np.dot(noise_segment[:, noise_ch], noise_segment[:, noise_ch])
                scalar = np.sqrt(y_clean_pw / ((10.0 ** (noise_snr / 10.0)) * y_noise_pw))
                noise = scalar * noise_segment[:, noise_ch]
                ns_signal[:, i] = ds_signal[:, i] + noise
    
        interp_signal = linear_interpolate(ns_signal, self.target_len)

        cond = torch.transpose(torch.FloatTensor(interp_signal), 0, 1)  # (12, 5000)
        target = torch.transpose(torch.FloatTensor(hr_signal), 0, 1)    # (12, 5000)

        return cond, target, filename

class ecg_test_dataset:
    def __init__(self, validation_indexes, opt):
        self.signals = validation_indexes
        self.target_len = opt['signal_length']
        self.down_sample = opt['downsample_rate']
    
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
        hr_signal = butter_bandpass_filter(data=hr_signal, lowcut=1, highcut=45, fs=500, order=2)

        # adjust to 5000
        if hr_signal.shape[0] < self.target_len:
            hr_signal = np.pad(hr_signal, (0, (self.target_len - hr_signal.shape[0])), 'constant')
        elif hr_signal.shape[0] > self.target_len:
            hr_signal = hr_signal[:self.target_len, :]
        assert hr_signal.shape[0] == self.target_len

        # Down-sample to 50Hz
        ds_signal = hr_signal[::self.down_sample]
        assert ds_signal.shape[0] == hr_signal.shape[0] // self.down_sample

        interp_signal = linear_interpolate(ds_signal, self.target_len)

        cond = torch.transpose(torch.FloatTensor(interp_signal), 0, 1)  # (12, 5000)
        target = torch.transpose(torch.FloatTensor(hr_signal), 0, 1)    # (12, 5000)

        return cond, target, filename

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
    elif mode == 'test':
        with open(opt['input_testing_file'], 'r', encoding='utf-8') as fi:
            testing_indexes = [x for x in fi.read().split('\n') if len(x) > 0]
    
    elif mode == 'test_ecg':
        with open(opt['input_ecg_testing_file'], 'r', encoding='utf-8') as fi:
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