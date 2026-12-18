"""Rebuild SNR curves, stratified averages and paired confidence intervals."""
import argparse
import csv
from pathlib import Path
from statistics import fmean
import numpy as np

ROOT = Path(__file__).resolve().parent / 'results'
SNR = (0, 5, 10, 15, 20)
METRICS = ('nmse', 'tce')
NAMES = ['CsiNet', 'CsiNet-Plus', 'SD-CsiNet', 'Coarse', 'Global', 'Swin-2', 'Swin-4']


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def collect():
    datasets = {}
    def add(key, suffix, pref='refined_', variant=None):
        records = {}
        for r in read(ROOT/suffix):
            if variant is not None and r['variant'] != variant:
                continue
            group = r['group']
            if group != 'overall':
                group += str(int(float(r['group_value'])))
            snr = float(r['snr_db'])
            assert snr in SNR and snr not in records.setdefault(group, {})
            records[group][snr] = [float(r[pref+m]) for m in METRICS]
        datasets[key] = {g: np.array([d[s] for s in SNR]) for g, d in records.items()}

    for name, tag in zip(NAMES[:3], ['sequence_csinet','sequence_csinet_plus','sd_csinet']):
        add(name, f'test_{tag}_awgn_tr38901_cr4.csv', '')
    path = 'test_onestep_video_swin_tr38901_cr'
    for cr in (4, 8, 16):
        tag = '' if cr == 4 else f' CR{cr}'
        file = path+f'{cr}_snrcond_repa05_g00_alpha09.csv'
        add('Coarse'+tag, file, 'coarse_')
        add('Swin-2'+tag, file)
    add('Global','test_onestep_vit_tr38901_cr4_snrcond_repa05_alpha09_g00.csv')
    add('Swin-4',path+'4_snrcond_repa05_w4x4x8.csv')
    add('Unconditioned',path+'4_nocond.csv')
    add('Small step',path+'4_snrcond_repa05_guidance00.csv')
    add('Guided',path+'4_snrcond_repa05_g05_alpha09.csv')
    for tag in ['full','no_snr','no_aux']:
        add(tag,'test_video_swin_three_ablation_alpha09_g00.csv',variant=tag)
    for file in sorted(ROOT.glob('val_*sweep*.csv')):
        add('val '+file.stem.split('_')[-1], file.name)
    return datasets


def paired(path):
    rows = read(path)
    assert len(rows)==2001 and [int(r['index']) for r in rows]==list(range(2001))
    col = lambda name: np.array([float(r[name]) for r in rows])
    print('Prefix length range',col('min_k').min(),col('max_k').max())
    for s in [3,30,60]:
        ix = col('speed')==s
        print('km/h, count, median motion energy',s,ix.sum(),np.median(col('motion_energy')[ix]))
    for v in [0,1]:
        print('scenario, count',v,(col('scenario')==v).sum())
    for model in ['coarse','global','w2','w4']:
        print(model,*[fmean(col(model+'_'+m)) for m in METRICS])
    out = []
    for a,b in [('global','w2'),('w2','w4')]:
        for m in METRICS:
            # Reset the generator so every endpoint uses the same paired resamples.
            rng = np.random.default_rng(2026)
            d = col(a+'_'+m) - col(b+'_'+m)
            means = np.concatenate([d[rng.integers(len(rows),size=(100,len(rows)))].mean(axis=1)
                                    for _ in range(100)])
            lo,hi = np.quantile(means,[.025,.975])
            out.append((a,b,m,d.mean(),lo,hi,(d>0).mean()))
            print('difference, CI, fraction improved',*out[-1])
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paired',type=Path,default=ROOT/'paired_10db.csv')
    parser.add_argument('--sweeps-only',action='store_true')
    args=parser.parse_args()
    data=collect()
    for label,groups in data.items():
        print(label, 'NMSE / TCE')
        for g,A in groups.items():
            print(f"  {g:14}",' '.join(f'{n:.6f}/{t:.6f}' for n,t in A), 'mean',
                  ' '.join(f'{v:.9f}' for v in A.mean(axis=0)))
    for a,b in [('Global','Swin-2'),('Swin-2','Swin-4'),('Coarse','Swin-2'),
                ('Coarse CR8','Swin-2 CR8'),('Coarse CR16','Swin-2 CR16'),
                ('full','no_aux'),('no_snr','full')]:
        for g,A in data[a].items():
            B=data[b][g]
            print(f'{a} to {b} {g} relative reduction (%)',100*(1-B.mean(axis=0)/A.mean(axis=0)))
    if not args.sweeps_only:
        paired(args.paired)
