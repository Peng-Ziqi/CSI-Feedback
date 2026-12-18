"""Paired CPU evaluation on a common coarse reconstruction at 10 dB."""
import argparse
import csv
from pathlib import Path
import time
import torch
from models.se_jscc_snrprior import SEJSCCSNRPrior
from models.onestep_video_swin_refiner import OneStepVideoSwinRefiner
from models.onestep_vit_refiner import OneStepViTRefiner
from benchmarks.complexity_analysis import VideoSwinMainHeadOnly, ViTMainHeadOnly


def read(path):
    return torch.load(path, map_location='cpu', weights_only=True, mmap=True)


def energy(x):
    return x.square().flatten(1).sum(1)


@torch.inference_mode()
def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--w4', type=Path, help='Override the four-frame checkpoint path')
    p.add_argument('--out', type=Path, default=Path('paired_10db.csv'))
    p.add_argument('--limit', type=int, default=2001)
    args = p.parse_args()
    torch.set_num_threads(4)
    data = read(args.root/'data/processed/test_tr38901_seq.pt')
    ck = args.root/'checkpoints'
    base = SEJSCCSNRPrior(cr=4)
    base.load_state_dict(read(ck/'final_unified_tr38901_cr4.pt'), assign=True)
    base.eval()
    nets = {}
    for name, tag in [('global','vit_snrcond_repa05'),('w2','snrcond_repa05'),('w4','snrcond_repa05_w4x4x8')]:
        model = (OneStepViTRefiner() if name == 'global' else
                 OneStepVideoSwinRefiner(window_size=(int(name[1]),4,8)))
        path = ck/f'onestep_video_swin_tr38901_cr4_{tag}.pt'
        if name == 'w4' and args.w4 is not None:
            path = args.w4
        model.load_state_dict(read(path))
        wrapper = ViTMainHeadOnly if name == 'global' else VideoSwinMainHeadOnly
        nets[name] = wrapper(model, True).eval()
    x_all = data['x'][:args.limit]
    torch.manual_seed(2026)
    start = time.monotonic()
    with args.out.open('x', newline='') as fp:
        writer = csv.writer(fp)
        writer.writerow(['index','speed','scenario','min_k','max_k','motion_energy']+
                        [f'{name}_{m}' for name in ['coarse',*nets] for m in ['nmse','tce']])
        for i in range(0,len(x_all),4):
            x = x_all[i:i+4]
            b = len(x)
            y, _, _, k = base(x.flatten(0,1), snr_db=10., gate_mode='estimate')
            y = y.reshape_as(x)
            k = k.reshape(b,8)
            z, t = torch.zeros_like(y), torch.full((b,1),0.5)
            estimates = [y]+[y + 0.9*net(z,y,t,t*20) for net in nets.values()]
            dx = torch.diff(x,dim=1)
            den, dden = energy(x), energy(dx)
            scores = [k.amin(1), k.amax(1), dden]
            for pred in estimates:
                scores.extend([energy(pred-x)/(den+1e-12),
                               energy(torch.diff(pred,dim=1)-dx)/(dden+1e-12)])
            for j in range(b):
                writer.writerow([i+j, int(data['speed_kmh'][i+j]), int(data['scenario_id'][i+j])]
                                +[s[j].item() for s in scores])
            fp.flush()
            if i%100==0 or i==4 or i+b==len(x_all):
                print(f'{i+b}/{len(x_all)} in {time.monotonic()-start:.1f}s',flush=True)


if __name__ == '__main__':
    run()
