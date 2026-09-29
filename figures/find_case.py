import csv
import numpy as np
import wfdb
import scipy.signal as signal
from scipy.interpolate import interp1d

FS = 500
DOWNSAMPLE = 10
TARGET_LEN = 5000
LEAD_IDX = 1

def butter_bandpass_filter(data, lowcut=1, highcut=45, fs=500, order=2):
    nyquist = 0.5 * fs
    b, a = signal.butter(order, [lowcut / nyquist, highcut / nyquist], btype='band', analog=False)
    out = np.zeros_like(data)
    for c in range(data.shape[1]):
        out[:, c] = signal.filtfilt(b, a, data[:, c])
    return out

def linear_interpolate(sig, target_len):
    orig_len = sig.shape[0]
    x_old = np.linspace(0, 1, orig_len)
    x_new = np.linspace(0, 1, target_len)
    out = np.zeros((target_len, sig.shape[1]), dtype=np.float32)
    for i in range(sig.shape[1]):
        f = interp1d(x_old, sig[:, i], kind='linear')
        out[:, i] = f(x_new)
    return out

norm_ids = set()
with open('/data/member1/user_fanyi000/nstdb/info.csv') as f:
    for row in csv.DictReader(f):
        if row['noise_type'] == 'norm':
            norm_ids.add(int(row['filename']))

with open('/home/fanyi000/FM/dataset_index/test.txt') as f:
    test_paths = [l.strip() for l in f if l.strip()]

candidates = []
for p in test_paths:
    fid = int(p.split('/')[-1].split('_')[0])
    if fid in norm_ids:
        candidates.append((fid, p))

print(f"scanning {len(candidates)} clean cases...")
scores = []
for fid, path in candidates[:300]:  # cap for speed
    try:
        hr_signal, meta = wfdb.rdsamp(path)
    except Exception:
        continue
    hr_signal = np.array(hr_signal, dtype=np.float32)
    hr_signal = butter_bandpass_filter(hr_signal, lowcut=1, highcut=45, fs=FS, order=2)
    if hr_signal.shape[0] > TARGET_LEN:
        hr_signal = hr_signal[:TARGET_LEN, :]
    ds_signal = hr_signal[::DOWNSAMPLE]
    lr_signal = linear_interpolate(ds_signal, TARGET_LEN)

    diff = hr_signal[:, LEAD_IDX] - lr_signal[:, LEAD_IDX]
    rmse = np.sqrt(np.mean(diff ** 2))
    sig_std = hr_signal[:, LEAD_IDX].std()
    scores.append((rmse, sig_std, fid, path))

scores.sort(reverse=True)
print("\ntop 15 cases by LR-HR RMSE (lead II):")
for rmse, sig_std, fid, path in scores[:15]:
    print(f"  fid={fid:5d}  rmse={rmse:.4f}  signal_std={sig_std:.4f}  rel={rmse/sig_std:.3f}  {path}")
