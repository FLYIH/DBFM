import os
import numpy as np
import wfdb
from scipy import signal
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE='/data/member1/user_fanyi000/chapman_sr'
D=dict(MSECG=f'{BASE}/sr_signal_msecg_ecg', DISR=f'{BASE}/sr_signal_diffusion_ecg_10x', FM=f'{BASE}/sr_signal_mix_pow2')
FS=500
LEADS=['I','II','III','aVR','aVL','aVF','V1','V2','V3','V4','V5','V6']
OUT='/home/fanyi000/FM/figures/sr_compare'
bp_b, bp_a = signal.butter(2,[1/250,45/250],btype='band')
def bandpass(x): return signal.filtfilt(bp_b,bp_a,x,axis=0)
gtmap={}
with open('/home/fanyi000/MSECG/dataset_index/ecg_test.txt') as f:
    for line in f:
        line=line.strip()
        if line: gtmap[os.path.basename(line)]=line
def load3(cid):
    gt,_=wfdb.rdsamp(gtmap[cid]); gt=bandpass(gt)
    return gt, np.load(f'{D["MSECG"]}/{cid}_sr.npy'), np.load(f'{D["DISR"]}/{cid}_sr.npy'), np.load(f'{D["FM"]}/{cid}_sr.npy')

def plot(cid, li, t0, t1):
    gt,ms,di,fm=load3(cid)
    a,b=int(t0*FS),int(t1*FS); b=min(b,5000); t=np.arange(a,b)/FS
    fig,ax=plt.subplots(figsize=(7, 2.7))
    ax.plot(t,gt[a:b,li],color='#1f5fd0',lw=2.2,label='GT')
    ax.plot(t,ms[a:b,li],color='#E69F00',lw=1.3,label='MSECG',alpha=.9)
    ax.plot(t,di[a:b,li],color='#2a9d2a',lw=1.3,label='DiSR-ECG',alpha=.9)
    ax.plot(t,fm[a:b,li],color='#e5352b',lw=1.5,label='DBFM')
    ax.set_xlabel('Time (seconds)', fontsize=13); ax.set_ylabel('Amplitude', fontsize=13)
    ax.tick_params(axis='both', labelsize=11)
    ax.legend(fontsize=10,loc='upper center'); ax.margins(x=0)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
    fig.tight_layout()
    p=f'{OUT}/{cid}_{LEADS[li]}_{t0}-{t1}.png'; fig.savefig(p,dpi=150); plt.close(fig); print(p)

plot('JS41952', 5, 3.8, 4.8)   # lead II, 3.8-4.8s
