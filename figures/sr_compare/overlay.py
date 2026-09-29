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

def bandpass(data, lo=1, hi=45, fs=500, order=2):
    nyq=0.5*fs; b,a=signal.butter(order,[lo/nyq,hi/nyq],btype='band')
    out=data.copy().astype(float)
    for c in range(out.shape[1]): out[:,c]=signal.filtfilt(b,a,out[:,c])
    return out
def hp(x, cut=20, fs=500, order=4):
    nyq=0.5*fs; b,a=signal.butter(order, cut/nyq, btype='high')
    return signal.filtfilt(b,a,x)

gtmap={}
with open('/home/fanyi000/MSECG/dataset_index/ecg_test.txt') as f:
    for line in f:
        line=line.strip()
        if line: gtmap[os.path.basename(line)]=line

def load(cid):
    gt,_=wfdb.rdsamp(gtmap[cid]); gt=bandpass(gt)
    return gt, np.load(f'{D["MSECG"]}/{cid}_sr.npy'), np.load(f'{D["DISR"]}/{cid}_sr.npy'), np.load(f'{D["FM"]}/{cid}_sr.npy')

COL=dict(GT='#111111', MSECG='#d62728', DISR='#1f77b4', FM='#2ca02c')

def overlay(ax, t, g, ms, di, fm):
    ax.plot(t, g,  color=COL['GT'],  lw=2.6, zorder=4)
    ax.plot(t, ms, color=COL['MSECG'], lw=1.3, alpha=.9, zorder=3)
    ax.plot(t, di, color=COL['DISR'],  lw=1.3, alpha=.9, zorder=2)
    ax.plot(t, fm, color=COL['FM'],    lw=1.5, alpha=.95, zorder=5)
    ax.margins(x=0); ax.grid(alpha=.2)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)

def auto_win(g, ms, di, fm, w=int(0.85*FS)):
    jit = np.maximum(np.abs(hp(ms-g)), np.abs(hp(di-g)))
    cs = np.convolve(jit, np.ones(w), 'valid')
    lo, hi = 300, len(g)-300-w
    seg = cs[lo:hi]
    return lo + int(np.argmax(seg))

def do(cid, li, tag='', wins=None):
    gt, ms, di, fm = load(cid)
    g_full, m_full, d_full, f_full = gt[:,li], ms[:,li], di[:,li], fm[:,li]
    # full
    fig, ax = plt.subplots(figsize=(13,3.0))
    t=np.arange(5000)/FS
    overlay(ax, t, g_full, m_full, d_full, f_full)
    fig.tight_layout(pad=0.3)
    p=f'{OUT}/OV_{cid}_{LEADS[li]}{tag}_full.png'; fig.savefig(p,dpi=140); plt.close(fig); print(p)
    # zoom
    if wins is None:
        s=auto_win(g_full, m_full, d_full, f_full); w=int(0.85*FS); wins=[(s/FS,(s+w)/FS)]
    for k,(t0,t1) in enumerate(wins):
        s,e=int(t0*FS),int(t1*FS); t=np.arange(s,e)/FS
        fig, ax = plt.subplots(figsize=(9,3.4))
        overlay(ax, t, g_full[s:e], m_full[s:e], d_full[s:e], f_full[s:e])
        fig.tight_layout(pad=0.3)
        suff = tag + (f'_z{k}' if len(wins)>1 else '_zoom')
        p=f'{OUT}/OV_{cid}_{LEADS[li]}{suff}.png'; fig.savefig(p,dpi=150); plt.close(fig); print(p)

do('JS00025', 3)                       # user request: aVR
do('JS10259', 8, wins=[(8.60,9.12)])
do('JS10560', 7)
do('JS12549', 8)
do('JS21176', 9)
do('JS18650', 10)
do('JS00625', 10)
do('JS13765', 11)
