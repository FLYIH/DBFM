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

CID='JS10259'; LI=8
T0,T1 = 8.60, 9.12

gt,_=wfdb.rdsamp(gtmap[CID]); gt=bandpass(gt)
ms=np.load(f'{D["MSECG"]}/{CID}_sr.npy'); di=np.load(f'{D["DISR"]}/{CID}_sr.npy'); fm=np.load(f'{D["FM"]}/{CID}_sr.npy')
s,e=int(T0*FS),int(T1*FS); t=np.arange(s,e)/FS; g=gt[s:e,LI]

panels=[('MSECG', ms[s:e,LI], '#d62728'),
        ('DiSR-ECG', di[s:e,LI], '#1f77b4'),
        ('ZTDFM', fm[s:e,LI], '#2ca02c')]

fig,axs=plt.subplots(4,1,figsize=(8.5,11),sharex=True,sharey=True)
axs[0].plot(t,g,color='#111',lw=3.0)
axs[0].set_title(f'Ground truth   ({CID}, lead {LEADS[LI]}, band-pass 1-45 Hz)',fontsize=13,loc='left')
for ax,(name,p,col) in zip(axs[1:],panels):
    rmse=float(np.sqrt(np.mean((p-g)**2)))
    d=p-g
    i=int(np.argmax(np.abs(d)))
    ax.plot(t,g,color='#9a9a9a',lw=4.0,label='GT',zorder=1,solid_capstyle='round')
    ax.plot(t,p,color=col,lw=2.4,label=name,zorder=3)
    ax.fill_between(t,g,p,color=col,alpha=0.20,lw=0,zorder=2)
    ax.annotate(f'{d[i]:+.2f} mV', xy=(t[i],p[i]), xytext=(t[i]+0.03, p[i]+0.5*np.sign(d[i])+0.1),
                fontsize=10, color=col, fontweight='bold',
                arrowprops=dict(arrowstyle='->',color=col,lw=1.2))
    ax.set_title(f'{name}      RMSE = {rmse:.3f} mV      max error = {d[i]:+.2f} mV',fontsize=13,loc='left')
    ax.legend(fontsize=10,loc='lower right')
for ax in axs:
    ax.grid(alpha=.25); ax.set_ylabel('mV'); ax.margins(x=0)
axs[-1].set_xlabel('time (s)')
fig.suptitle(f'{CID}   lead {LEADS[LI]}   {T0:.2f}-{T1:.2f}s ({(T1-T0)*1000:.0f} ms)\n'
             f'ZTDFM tracks GT; MSECG & DiSR-ECG over-shoot the R/S peaks',fontsize=12)
fig.tight_layout(rect=(0,0,1,0.96))
outp=f'{OUT}/FINAL2_{CID}_{LEADS[LI]}.png'
fig.savefig(outp,dpi=150); print(outp)
