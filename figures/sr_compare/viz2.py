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
os.makedirs(OUT, exist_ok=True)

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

def load_all(cid):
    gt,_=wfdb.rdsamp(gtmap[cid]); gt=bandpass(gt)
    ms=np.load(f'{D["MSECG"]}/{cid}_sr.npy'); di=np.load(f'{D["DISR"]}/{cid}_sr.npy'); fm=np.load(f'{D["FM"]}/{cid}_sr.npy')
    return gt,ms,di,fm

LO,HI=300,4650   # exclude filtfilt edge zones

def best_lw(gt,ms,di,fm,win=int(1.7*FS)):
    best=None
    for li in range(12):
        g=gt[:,li]
        eo=(np.abs(g-ms[:,li])+np.abs(g-di[:,li]))/2
        ef=np.abs(g-fm[:,li])
        c=eo-ef
        cs=np.convolve(c,np.ones(win),'valid')
        for s in range(LO,HI-win,20):
            g_w=g[s:s+win]
            amp=np.percentile(g_w,98)-np.percentile(g_w,2)
            score=(cs[s]/win)*amp
            if best is None or score>best[0]:
                best=(score,li,s,win)
    return best

cands=['JS08262','JS10259','JS10294','JS02946','JS01508','JS06898','JS10013','JS03280']
summary=[]
for cid in cands:
    gt,ms,di,fm=load_all(cid)
    score,li,s,win=best_lw(gt,ms,di,fm)
    sl=slice(s,s+win); t=np.arange(s,s+win)/FS
    preds=[('GT',gt,'k'),('MSECG',ms,'#d62728'),('DiSR-ECG',di,'#1f77b4'),('ZTDFM',fm,'#2ca02c')]
    fig,axs=plt.subplots(4,1,figsize=(9,8),sharex=True,sharey=True)
    g=gt[sl,li]
    for ax,(name,arr,col) in zip(axs,preds):
        ax.plot(t,g,color='k',lw=2.2,label='GT',alpha=.55 if name!='GT' else 1)
        if name!='GT':
            ax.plot(t,arr[sl,li],color=col,lw=1.4,label=name)
            rmse=np.sqrt(np.mean((arr[sl,li]-g)**2))
            ax.set_title(f'{name}   window RMSE={rmse:.3f} mV',fontsize=10,loc='left')
        else:
            ax.set_title('GT (bandpass 1-45 Hz)',fontsize=10,loc='left')
        ax.legend(fontsize=8,loc='upper right'); ax.grid(alpha=.25)
    axs[-1].set_xlabel('time (s)')
    fig.suptitle(f'{cid}   lead {LEADS[li]}   {s/FS:.2f}-{(s+win)/FS:.2f}s',fontsize=12)
    fig.tight_layout()
    fig.savefig(f'{OUT}/{cid}_lead{LEADS[li]}.png',dpi=120)
    plt.close(fig)
    rm=lambda a: np.sqrt(np.mean((a[sl,li]-g)**2))
    summary.append((cid,LEADS[li],f'{s/FS:.2f}-{(s+win)/FS:.2f}',rm(ms),rm(di),rm(fm)))

print(f"{'id':9}{'lead':5}{'window':12}{'MSECG':>8}{'DiSR':>8}{'ZTDFM':>8}")
for r in summary:
    print(f"{r[0]:9}{r[1]:5}{r[2]:12}{r[3]:8.3f}{r[4]:8.3f}{r[5]:8.3f}")
