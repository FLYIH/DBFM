import os, json
import numpy as np
import wfdb
from scipy import signal

BASE='/data/member1/user_fanyi000/chapman_sr'
D=dict(MSECG=f'{BASE}/sr_signal_msecg_ecg', DISR=f'{BASE}/sr_signal_diffusion_ecg_10x', FM=f'{BASE}/sr_signal_nocolor_1')
FS=500
LEADS=['I','II','III','aVR','aVL','aVF','V1','V2','V3','V4','V5','V6']
OUT='/tmp/claude-1008/-home-fanyi000/e5e01aaa-6ac7-4fd0-8a29-88ffbe41391b/scratchpad/out3'
os.makedirs(OUT, exist_ok=True)

bp_b, bp_a = signal.butter(2,[1/250,45/250],btype='band')
hp_b, hp_a = signal.butter(4, 15/250, btype='high')
def bandpass(x): return signal.filtfilt(bp_b,bp_a,x,axis=0)
def hp(x): return signal.filtfilt(hp_b,hp_a,x,axis=0)

gtmap={}
with open('/home/fanyi000/MSECG/dataset_index/ecg_test.txt') as f:
    for line in f:
        line=line.strip()
        if line: gtmap[os.path.basename(line)]=line

def ids_in(d): return set(f.split('_')[0] for f in os.listdir(d) if f.endswith('_sr.npy'))
common = sorted(ids_in(D['MSECG']) & ids_in(D['DISR']) & ids_in(D['FM']) & set(gtmap))
rng=np.random.default_rng(3)
sample = sorted(rng.choice(common, size=2000, replace=False))
print('scanning', len(sample), flush=True)

W=int(1.4*FS)
K=np.ones(W)
LEAD_SET=[1,7,8,9,10,11]
res=[]
for k,cid in enumerate(sample):
    if k%400==0: print(k, len(res), flush=True)
    try: gt,_=wfdb.rdsamp(gtmap[cid])
    except Exception: continue
    gt=bandpass(gt)
    ms=np.load(f'{D["MSECG"]}/{cid}_sr.npy'); di=np.load(f'{D["DISR"]}/{cid}_sr.npy'); fm=np.load(f'{D["FM"]}/{cid}_sr.npy')
    am=np.abs(ms-gt); ad=np.abs(di-gt); af=np.abs(fm-gt)
    hm=np.abs(hp(ms-gt)); hd=np.abs(hp(di-gt)); hf=np.abs(hp(fm-gt))
    for li in LEAD_SET:
        g=gt[:,li]
        Am=np.convolve(am[:,li],K,'valid')/W; Ad=np.convolve(ad[:,li],K,'valid')/W; Af=np.convolve(af[:,li],K,'valid')/W
        Hm=np.convolve(hm[:,li],K,'valid')/W; Hd=np.convolve(hd[:,li],K,'valid')/W; Hf=np.convolve(hf[:,li],K,'valid')/W
        g2=np.convolve(g*g,K,'valid')/W; g1=np.convolve(g,K,'valid')/W
        gstd=np.sqrt(np.maximum(g2-g1*g1,0))
        n=len(Am); lo,hi=400,min(n,4600-0)
        idx=np.arange(lo,hi)
        Amin=np.minimum(Am[idx],Ad[idx]); Hmin=np.minimum(Hm[idx],Hd[idx])
        with np.errstate(divide='ignore',invalid='ignore'):
            acc_ratio=Amin/Af[idx]; jit_ratio=Hmin/np.maximum(Hf[idx],1e-6)
        gate=(gstd[idx]>0.15)&(Af[idx]<Amin*0.7)&(Hf[idx]<Hmin*0.65)
        score=(acc_ratio-1)*1.0 + (jit_ratio-1)*0.6 + (Amin-Af[idx])*8
        score=np.where(gate,score,-1e9)
        j=int(np.argmax(score))
        if score[j]<=0: continue
        s=idx[j]
        res.append((float(score[j]),cid,li,int(s),float(Hm[s]),float(Hd[s]),float(Hf[s]),float(Am[s]),float(Ad[s]),float(Af[s])))

res.sort(reverse=True)
seen=set(); top=[]
for r in res:
    if r[1] in seen: continue
    seen.add(r[1]); top.append(r)
    if len(top)>=30: break

print(f"\n{'id':9}{'ld':4}{'t0':>6}  {'jit_ms':>8}{'jit_di':>8}{'jit_fm':>8}  {'ae_ms':>8}{'ae_di':>8}{'ae_fm':>8}", flush=True)
for r in top:
    sc,cid,li,s,jm,jd,jf,am,ad,af=r
    print(f"{cid:9}{LEADS[li]:4}{s/FS:6.2f}  {jm:8.4f}{jd:8.4f}{jf:8.4f}  {am:8.4f}{ad:8.4f}{af:8.4f}", flush=True)
json.dump([[r[1],int(r[2]),round(r[3]/FS,2)] for r in top], open(f'{OUT}/top3.json','w'))
print('DONE', flush=True)
