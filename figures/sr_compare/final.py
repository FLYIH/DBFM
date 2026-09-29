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
OUT='/tmp/claude-1008/-home-fanyi000/e5e01aaa-6ac7-4fd0-8a29-88ffbe41391b/scratchpad/out'

def bandpass(data, lowcut=1, highcut=45, fs=500, order=2):
    nyq=0.5*fs
    b,a=signal.butter(order,[lowcut/nyq, highcut/nyq], btype='band')
    out=data.copy().astype(float)
    for c in range(out.shape[1]):
        out[:,c]=signal.filtfilt(b,a,out[:,c])
    return out

gtmap={}
with open('/home/fanyi000/MSECG/dataset_index/ecg_test.txt') as f:
    for line in f:
        line=line.strip()
        if line: gtmap[os.path.basename(line)]=line

CID='JS10294'; LI=8            # lead V3
START=int(5.42*FS); WIN=int(1.75*FS)

gt,_=wfdb.rdsamp(gtmap[CID]); gt=bandpass(gt)
ms=np.load(f'{D["MSECG"]}/{CID}_sr.npy')
di=np.load(f'{D["DISR"]}/{CID}_sr.npy')
fm=np.load(f'{D["FM"]}/{CID}_sr.npy')

sl=slice(START,START+WIN); t=np.arange(START,START+WIN)/FS
g=gt[sl,LI]

panels=[('MSECG', ms, '#d62728'),
        ('DiSR-ECG', di, '#1f77b4'),
        ('ZTDFM', fm, '#2ca02c')]

fig,axs=plt.subplots(4,1,figsize=(10,9),sharex=True,sharey=True)
axs[0].plot(t,g,color='#111111',lw=2.0)
axs[0].set_title('Ground truth  (Chapman, lead V3, band-pass 1–45 Hz)',fontsize=11,loc='left')
for ax,(name,arr,col) in zip(axs[1:],panels):
    p=arr[sl,LI]
    rmse=float(np.sqrt(np.mean((p-g)**2)))
    mad=float(np.max(np.abs(p-g)))
    ax.plot(t,g,color='#999999',lw=2.4,label='GT',zorder=1)
    ax.plot(t,p,color=col,lw=1.5,label=name,zorder=2)
    ax.set_title(f'{name}     window RMSE = {rmse:.3f} mV     max abs error = {mad:.2f} mV',
                 fontsize=11,loc='left')
    ax.legend(fontsize=9,loc='upper right')
for ax in axs:
    ax.grid(alpha=.25); ax.set_ylabel('mV')
axs[-1].set_xlabel('time (s)')
fig.suptitle(f'{CID} — ZTDFM tracks GT; MSECG & DiSR-ECG over-shoot R/S peaks',fontsize=13)
fig.tight_layout()
p1=f'{OUT}/FINAL_{CID}_V3.png'
fig.savefig(p1,dpi=140)
print(p1)

# overlay version
fig2,ax=plt.subplots(figsize=(11,4))
ax.plot(t,g,color='#111111',lw=2.6,label='GT')
for name,arr,col in panels:
    ax.plot(t,arr[sl,LI],color=col,lw=1.4,label=name,alpha=.9)
ax.grid(alpha=.25); ax.set_xlabel('time (s)'); ax.set_ylabel('mV')
ax.legend(fontsize=9,ncol=4,loc='upper right')
ax.set_title(f'{CID}  lead V3  {START/FS:.2f}–{(START+WIN)/FS:.2f}s',fontsize=12)
fig2.tight_layout()
p2=f'{OUT}/FINAL_{CID}_V3_overlay.png'
fig2.savefig(p2,dpi=140)
print(p2)
