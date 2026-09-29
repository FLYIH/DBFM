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
OUT='/tmp/claude-1008/-home-fanyi000/e5e01aaa-6ac7-4fd0-8a29-88ffbe41391b/scratchpad/out3'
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

def plot(cid, li, t0, dur=2.0):
    gt,ms,di,fm=load3(cid)
    t1=t0+dur
    a,b=int(t0*FS),int(t1*FS); b=min(b,5000); t=np.arange(a,b)/FS
    fig,ax=plt.subplots(figsize=(9,3.1))
    ax.plot(t,gt[a:b,li],color='#1f5fd0',lw=1.7,label='GT')
    ax.plot(t,ms[a:b,li],color='#e5352b',lw=0.9,label='MSECG',alpha=.9)
    ax.plot(t,di[a:b,li],color='#2a9d2a',lw=0.9,label='DiSR-ECG',alpha=.9)
    ax.plot(t,fm[a:b,li],color='#000000',lw=1.6,label='ZTDFM')
    ax.set_xlabel('Time (seconds)'); ax.set_ylabel('Amplitude')
    ax.legend(fontsize=7,loc='lower right'); ax.margins(x=0)
    fig.tight_layout()
    p=f'{OUT}/Z_{cid}_{LEADS[li]}.png'; fig.savefig(p,dpi=150); plt.close(fig); print(p)

jobs=[
 ('JS16064',8,1.55),('JS41952',7,3.15),('JS41789',8,3.0),('JS42429',8,0.6),
 ('JS14721',8,2.6),('JS21299',8,5.2),('JS25571',8,5.0),('JS00322',9,5.4),
 ('JS16143',8,8.05),('JS09908',8,8.1),('JS36040',8,7.55),('JS18336',7,7.4),
 ('JS12919',8,8.1),('JS06400',11,8.1),('JS34936',9,8.05),
]
for j in jobs: plot(*j)
