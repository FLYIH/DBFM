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

CID='JS11274'
gt,ms,di,fm=load3(CID)
t=np.arange(5000)/FS

# 1) full 10s, lead V2 (the lead used in the zoom), overlay
li=7
fig,ax=plt.subplots(figsize=(15,3.2))
ax.plot(t,gt[:,li],color='#1f5fd0',lw=1.4,label='GT')
ax.plot(t,ms[:,li],color='#e5352b',lw=0.7,label='MSECG',alpha=.85)
ax.plot(t,di[:,li],color='#2a9d2a',lw=0.7,label='DiSR-ECG',alpha=.85)
ax.plot(t,fm[:,li],color='#000000',lw=1.2,label='ZTDFM')
ax.set_xlabel('Time (seconds)'); ax.set_ylabel('Amplitude')
ax.legend(fontsize=8,loc='upper right'); ax.margins(x=0)
fig.tight_layout()
p1=f'{OUT}/full_{CID}_{LEADS[li]}.png'; fig.savefig(p1,dpi=150); plt.close(fig); print(p1)

# 2) full 10s, all 12 leads grid
fig,axes=plt.subplots(12,1,figsize=(15,18),sharex=True)
for i,ax in enumerate(axes):
    ax.plot(t,gt[:,i],color='#1f5fd0',lw=1.1)
    ax.plot(t,ms[:,i],color='#e5352b',lw=0.6,alpha=.85)
    ax.plot(t,di[:,i],color='#2a9d2a',lw=0.6,alpha=.85)
    ax.plot(t,fm[:,i],color='#000000',lw=0.9)
    ax.set_ylabel(LEADS[i],fontsize=9,rotation=0,labelpad=18)
    ax.margins(x=0); ax.set_yticks([])
axes[0].legend(['GT','MSECG','DiSR-ECG','ZTDFM'],fontsize=8,loc='upper right',ncol=4)
axes[-1].set_xlabel('Time (seconds)')
fig.suptitle(f'{CID} — all 12 leads, full 10 s',fontsize=12)
fig.tight_layout(rect=(0,0,1,0.97))
p2=f'{OUT}/full12_{CID}.png'; fig.savefig(p2,dpi=130); plt.close(fig); print(p2)
