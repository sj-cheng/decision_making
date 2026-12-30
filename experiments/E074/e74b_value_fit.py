"""Learn pairwise and absolute double-capture predictions from matched continuations."""
import os
import fcntl
import shutil
import sys
import time
from itertools import combinations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

import e74b_transfer as b
from advanced_network_runs import TRAIN

OUT = b.OUT/'value_campaign'
WIDTHS = ((128,2), (256,4))
SEEDS = (751,752,753)
LOCAL = 40
EXTRA = 22


class Critic(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        self.register_buffer('mean', torch.zeros(LOCAL+EXTRA))
        self.register_buffer('scale', torch.ones(LOCAL+EXTRA))
        layers = []
        for d in range(depth):
            layers.extend((nn.Linear(LOCAL+EXTRA if d == 0 else width,width),nn.LayerNorm(width),nn.SiLU()))
        self.net = nn.Sequential(*layers, nn.Linear(width,1))

    def forward(self, x):
        return self.net(((x-self.mean)/self.scale).clamp(-8,8)).squeeze(-1)


def dataset(split, stage):
    pairs, outcomes, weights = [], [], []
    old_cases = b.a.base.TRAIN if split == 'train' else b.a.base.VALID
    roots = [b.a.OUT] if stage == 'pilot' else [b.a.OUT, b.OUT]
    for root in roots:
        for c in old_cases:
            with np.load(root/'labels'/(c['case']+'.npz')) as f:
                pairs.extend(np.pad(f['pairs'], ((0,0),(0,0),(0,EXTRA))))
                outcomes.extend(f['outcomes'])
                weights.extend([1.] * len(f['pairs']))
    if stage in ('scratch', 'transfer'):
        for c in TRAIN if split == 'train' else b.a.base.VALID:
            for group in b.a.read(OUT/'branches'/(c['case']+'.json')):
                rows = group['rows']
                for l,r in combinations(rows,2):
                    pairs.append([l['x'],r['x']])
                    outcomes.append([l['outcome'],r['outcome']])
                    weights.append(2 / (len(rows)*(len(rows)-1)))
    return [torch.tensor(np.asarray(arr),dtype=torch.float32,device='cuda') for arr in (pairs,outcomes,weights)]


def labels(data):
    x,o,w = data
    double = (o[:,:,0]==2).float()
    delta = double[:,0]-double[:,1]
    count = o[:,0,0]-o[:,1,0]
    times = torch.where(o[:,:,0]==2,o[:,:,2],o[:,:,1])
    earlier = times[:,1]-times[:,0]
    advantage = torch.where(delta!=0,delta,torch.where(count!=0,count,earlier))
    importance = torch.where(delta!=0,1.,torch.where(count!=0,.4, .08*(earlier!=0).float()))
    return x,double,advantage.sign(),importance*w,w


def objective(z, d, sign, priority, weight):
    diff = z[:,0]-z[:,1]
    rank = (F.softplus(-sign*diff)*priority).sum()/priority.sum().clamp_min(.001)
    absolute = (F.binary_cross_entropy_with_logits(z,d,reduction='none').mean(-1)*weight).sum()/weight.sum()
    return rank+.25*absolute


def metrics(z, data):
    x,d,sign,priority,weight = data
    diff = z[:,0]-z[:,1]
    mask = d[:,0]!=d[:,1]
    loss = F.softplus(-sign[mask]*diff[mask])
    return dict(pairs=int(len(x)),double_disagreements=int(mask.sum()),
                double_pair_bce=float((loss*weight[mask]).sum()/weight[mask].sum()),
                double_pair_accuracy=float(((diff[mask]*sign[mask]>0)*weight[mask]).sum()/weight[mask].sum()),
                loss=float(objective(z,d,sign,priority,weight)))


def fit(stage):
    dest = OUT/stage
    dest.mkdir(exist_ok=True,parents=True)
    training,valid = [labels(dataset(s,stage)) for s in ('train','valid')]
    if stage in ('scratch', 'transfer'):
        current = valid[0][:,0,LOCAL] == 1
        valid = [v[current] for v in valid]
    x = training[0]
    if not ((valid[1][:,0]!=valid[1][:,1]).any() and (training[1][:,0]!=training[1][:,1]).any()):
        raise ValueError('missing double-disagreement pairs')
    steps = 1800 if stage=='pilot' else 3600
    summary = {}
    for width,depth in WIDTHS:
        for seed in SEEDS:
            tag=f'w{width}_s{seed}'
            path=dest/(tag+'.pt')
            if (dest/(tag+'.json')).exists():
                summary[tag]=b.a.read(dest/(tag+'.json'))
                continue
            torch.manual_seed(seed)
            model=Critic(width,depth).cuda()
            model.mean.copy_(x.mean((0,1)))
            model.scale.copy_(x.reshape(-1,x.shape[-1]).std(0).clamp_min(.1))
            if stage == 'transfer':
                extra_mean=model.mean[LOCAL:].clone()
                extra_scale=model.scale[LOCAL:].clone()
                source=OUT/'intermediate'/f'{tag}.pt'
                model.load_state_dict(torch.load(source,map_location='cuda',weights_only=True))
                model.mean[LOCAL:].copy_(extra_mean)
                model.scale[LOCAL:].copy_(extra_scale)
                with torch.no_grad():
                    model.net[0].weight[:,LOCAL:].zero_()
            optimizer=torch.optim.AdamW(model.parameters(),lr=.00025,weight_decay=.02)
            best=float('inf')
            for step in range(1,steps+1):
                idx=torch.randint(len(x),(96,),device='cuda')
                xx,d,s,p,w=[v[idx] for v in training]
                loss=objective(model(xx),d,s,p,w)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),2.)
                optimizer.step()
                if step % 100 == 0 or (stage != 'pilot' and step in (1, 10, 25, 50)):
                    with torch.no_grad():
                        val=metrics(model(valid[0]),valid)
                    if val['double_pair_bce'] < best:
                        best=val['double_pair_bce']
                        tmp=path.with_suffix('.tmp')
                        torch.save(model.state_dict(),tmp)
                        tmp.replace(path)
                        summary[tag]=dict(**val, step=step)
                    b.a.save(dest/'progress.json',dict(model=tag, step=step, budget=steps))
            b.a.save(dest/(tag+'.json'),summary[tag])
    # Ensemble the three seeds of one capacity. Compare ensembles on validation only.
    ensembles={}
    for width,depth in WIDTHS:
        models=load_ensemble(stage,width,device='cuda')
        with torch.no_grad():
            z=torch.stack([m(valid[0]) for m in models]).mean(0)
            ensembles[width]=metrics(z,valid)
    winner=min(ensembles,key=lambda k:ensembles[k]['double_pair_bce'])
    b.a.save(dest/'fit.json',dict(selected_width=winner, ensembles=ensembles, models=summary,
        train_pairs=len(training[0]),train_double_disagreements=int((training[1][:,0]!=training[1][:,1]).sum()),
        validation_pairs=len(valid[0]),updates_per_seed=steps))


def load_ensemble(stage,width,device='cpu'):
    nets=[]
    for seed in SEEDS:
        net=Critic(width,dict(WIDTHS)[width]).to(device)
        net.load_state_dict(torch.load(OUT/stage/f'w{width}_s{seed}.pt',map_location=device,weights_only=True))
        nets.append(net.eval())
    return nets


def ensure_intermediate():
    with (OUT/'intermediate.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not (OUT/'intermediate'/'fit.json').exists():
            fit('intermediate')


if __name__ == '__main__':
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='1':
        raise RuntimeError('this experiment is assigned to physical GPU 1')
    torch.set_num_threads(1)
    stage=sys.argv[1]
    if stage=='intermediate':
        expected=[b.OUT/'labels'/(c['case']+'.npz') for c in b.a.base.TRAIN+b.a.base.VALID]
        while not all(p.exists() for p in expected):
            time.sleep(45)
        ensure_intermediate()
    elif stage=='full':
        fit('scratch')
        ensure_intermediate()
        fit('transfer')
        stages={s:b.a.read(OUT/s/'fit.json') for s in ('scratch','transfer')}
        winner=min(stages,key=lambda s:stages[s]['ensembles'][str(stages[s]['selected_width'])]['double_pair_bce'])
        width=stages[winner]['selected_width']
        dest=OUT/'full'
        dest.mkdir(exist_ok=True)
        for seed in SEEDS:
            filename=f'w{width}_s{seed}.pt'
            shutil.copyfile(OUT/winner/filename,dest/filename)
        b.a.save(dest/'fit.json',dict(selected_stage=winner,selected_width=width,comparisons=stages))
    else:
        fit(stage)
