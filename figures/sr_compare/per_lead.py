import os
import numpy as np
import wfdb
from scipy import signal
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE='/data/member1/user_fanyi000/chapman_sr'
D=dict(MSECG=f'{BASE}/sr_signal_msecg_ecg', DISR=f'{BASE}/sr_signal_diffusion_ecg_10x', FM=f'{BASE}/sr_signal_nocolor_1')
FS=500
LEADS=['I','II','III','aVR','aVL','aVF','V1','V2','V3','V4','V5','V6']
OUT='/home/fanyi000/FM/figures/sr_compare/JS41952_leads'
os.makedirs(OUT, exist_ok=True)
bp_b, bp_a = signal.butter(2,[1/250,45/250],btype='band')
def bandpass(x): return signal.filtfilt(bp_b,bp_a,x,axis=0)
gtmap={}
with open('/home/fanyi000/MSECG/dataset_index/ecg_test.txt') as f:
    for line in f:
        line=line.strip()
        if line: gtmap[os.path.basename(line)]=line

CID='JS41952'
T0,T1 = 3.85, 5.15
gt,_=wfdb.rdsamp(gtmap[CID]); gt=bandpass(gt)
ms=np.load(f'{D["MSECG"]}/{CID}_sr.npy'); di=np.load(f'{D["DISR"]}/{CID}_sr.npy'); fm=np.load(f'{D["FM"]}/{CID}_sr.npy')
a,b=int(T0*FS),int(T1*FS); t=np.arange(a,b)/FS

for li in range(12):
    fig,ax=plt.subplots(figsize=(9,3.0))
    ax.plot(t,gt[a:b,li],color='#1f5fd0',lw=1.7,label='GT')
    ax.plot(t,ms[a:b,li],color='#e5352b',lw=0.9,label='MSECG',alpha=.9)
    ax.plot(t,di[a:b,li],color='#2a9d2a',lw=0.9,label='DiSR-ECG',alpha=.9)
    ax.plot(t,fm[a:b,li],color='#000000',lw=1.6,label='ZTDFM')
    ax.set_xlabel('Time (seconds)'); ax.set_ylabel('Amplitude')
    ax.legend(fontsize=7,loc='lower right'); ax.margins(x=0)
    fig.tight_layout()
    p=f'{OUT}/{CID}_{LEADS[li]}.png'
    fig.savefig(p,dpi=150); plt.close(fig); print(p)
