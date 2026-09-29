import os, csv, numpy as np

BASE='/data/member1/user_fanyi000/chapman_sr'
D_MSECG=f'{BASE}/sr_signal_msecg_ecg'
D_DISR=f'{BASE}/sr_signal_diffusion_ecg_10x'
D_FM=f'{BASE}/sr_signal_nocolor_1'

def ids_in(d):
    return set(f.split('_')[0] for f in os.listdir(d) if f.endswith('_sr.npy'))

common = ids_in(D_MSECG) & ids_in(D_DISR) & ids_in(D_FM)
print('common cases:', len(common))

def norm_id(x):
    x=x.strip()
    if x.startswith('JS'): x=x[2:]
    return x.lstrip('0') or '0'

def load_csv(path):
    m={}
    with open(path) as f:
        for r in csv.DictReader(f):
            m[norm_id(r['id'])] = {k: float(v) for k,v in r.items() if k!='id'}
    return m

msecg = load_csv('/home/fanyi000/MSECG/msecg_10x_chapman.csv')
disr  = load_csv('/home/fanyi000/DiSR-ECG/DISRECG_10x_chapman.csv')
fm    = load_csv('/home/fanyi000/FM/fm_no_color_chapman.csv')

# gt path map
gtmap={}
with open('/home/fanyi000/MSECG/dataset_index/ecg_test.txt') as f:
    for line in f:
        line=line.strip()
        if not line: continue
        js=os.path.basename(line)   # JS00029
        gtmap[js]=line

rows=[]
for cid in common:            # cid like JS00001
    nid=norm_id(cid)
    if nid not in msecg or nid not in disr or nid not in fm: continue
    if cid not in gtmap: continue
    mm,dd,ff = msecg[nid], disr[nid], fm[nid]
    # want fm good, msecg & disr bad
    fm_rmse=ff['RMSE']; other=min(mm['RMSE'], dd['RMSE'])
    score = other - fm_rmse          # large positive => fm much better than both
    rows.append((score, cid, fm_rmse, mm['RMSE'], dd['RMSE'], ff['SSIM'], mm['SSIM'], dd['SSIM']))

rows.sort(reverse=True)
print(f"{'id':10} {'fm_rmse':>9} {'ms_rmse':>9} {'di_rmse':>9} {'fm_ssim':>8} {'ms_ssim':>8} {'di_ssim':>8}")
for r in rows[:25]:
    _,cid,fr,mr,dr,fs,ms,ds = r
    print(f"{cid:10} {fr:9.4f} {mr:9.4f} {dr:9.4f} {fs:8.3f} {ms:8.3f} {ds:8.3f}")
