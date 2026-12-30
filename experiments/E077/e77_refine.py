"""Distil the validation-selected team critic to local actors and test extra PPO on matched rollouts."""
from concurrent.futures import ProcessPoolExecutor
import os
import subprocess
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

import e77_actor as a
import e77_value as value
e=a.e
OUT=a.OUT/'refine'
ROUNDS=6


def tag(seed,k,kind):
    return f'outcome_{seed}' if k==0 else f'refine_{kind}{k}_{seed}'


def collect(job):
    seed,k,c=job
    dest=OUT/'rollouts'/str(seed)/str(k)/(c['case']+'.npz')
    if dest.exists():return
    torch.manual_seed(c['seed']+seed*8+k)
    actor=a.Actor(c,tag(seed,k-1,'ppo'),sample=True)
    outcome=e.base.geometry.outcome(e.simulate(c,actor))
    teacher=e.read(value.OUT/'selected.json')
    v=value.load_scorer(teacher['kind'],teacher['seed'])
    targets=[]
    for rr in actor.records:
        assert len(rr)==2
        x,y=(r[1] for r in rr)
        if len(x) and len(y):
            scores=value.score_matrix(v,x,y)
            assert np.isfinite(scores).all() and scores.shape==(len(x),len(y))
            targets.extend(np.unravel_index(scores.argmax(),scores.shape))
        else:
            targets.extend((-1,-1))
    ret=float(outcome['captures']==2)*.99**np.arange(len(actor.records)-1,-1,-1,dtype=np.float32)
    e.archive(dest,[r for cycle in actor.records for r in cycle],target=np.asarray(targets),ret=np.repeat(ret,2))


def sampled(seed,k):
    # Identical starts for all three seeds and both students.
    cs=e.camp.fit.TRAIN
    return [cs[i] for i in np.random.default_rng(77080+k).choice(len(cs),48,replace=False)]


def update(seed,k):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='3':raise RuntimeError('physical GPU 3 required')
    torch.manual_seed(seed+k)
    networks=[]
    for kind in ('il','ppo'):
        net=e.RankNet('gru').cuda().train()
        net.load_state_dict(torch.load(a.MODELS/(tag(seed,k-1,kind)+'.pt'),weights_only=True))
        networks.append(net)
    critic=nn.Sequential(nn.Linear(2*e.base.STATE_DIM,128),nn.SiLU(),nn.Linear(128,1)).cuda()
    if k>1:critic.load_state_dict(torch.load(OUT/f'critic_{seed}_{k-1}.pt',weights_only=True))
    opts=[torch.optim.AdamW(networks[0].parameters(),lr=.0001),
          torch.optim.AdamW([*networks[1].parameters(),*critic.parameters()],lr=.0001)]
    keys='h x n j lp ret target'.split()
    chunks={key:[] for key in keys+['team']}
    for c in sampled(seed,k):
        with np.load(OUT/'rollouts'/str(seed)/str(k)/(c['case']+'.npz')) as f:
            for key in keys:chunks[key].append(f[key])
            chunks['team'].append(np.repeat(f['h'][:,-1].reshape(-1,e.base.STATE_DIM*2),2,axis=0))
    h,x,n,j,lp,ret,target,team=[torch.from_numpy(np.concatenate(b)).cuda() for b in chunks.values()]
    valid=torch.where((n>1)&(j>=0)&(target>=0))[0]
    assert len(valid)>1 and (target[valid]<n[valid]).all() and (j[valid]<n[valid]).all()
    with torch.no_grad():
        adv=ret-critic(team).flatten()
        adv=(adv-adv[valid].mean())/adv[valid].std().clamp_min(.01)
    for _ in range(4):
        for ix in valid[torch.randperm(len(valid),device='cuda')].split(128):
            for i,net in enumerate(networks):
                z=a.logits(net,h,x,n,ix)
                loss=F.cross_entropy(z,target[ix])
                if i==1:
                    dist=torch.distributions.Categorical(logits=z)
                    ratio=(dist.log_prob(j[ix])-lp[ix]).exp()
                    loss=loss-torch.minimum(ratio*adv[ix],ratio.clamp(.8,1.2)*adv[ix]).mean()+.5*F.mse_loss(critic(team[ix]).flatten(),ret[ix])-.01*dist.entropy().mean()
                opts[i].zero_grad();loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),.5,error_if_nonfinite=True)
                opts[i].step()
    for kind,net in zip(('il','ppo'),networks):
        e.chunks.atomic(net.state_dict(),a.MODELS/(tag(seed,k,kind)+'.pt'))
        if k==ROUNDS:e.chunks.atomic(net.state_dict(),a.MODELS/f'refine_{kind}_{seed}.pt')
    e.chunks.atomic(critic.state_dict(),OUT/f'critic_{seed}_{k}.pt')
    e.save(OUT/f'round_{seed}_{k}.json',dict(cases=48,decisions=int(len(valid))))
    if k==ROUNDS:e.save(OUT/f'done_{seed}.json',dict(rounds=ROUNDS,episodes=48*ROUNDS))


if __name__=='__main__':
    torch.set_num_threads(1)
    if len(sys.argv)>1:update(int(sys.argv[1]),int(sys.argv[2]))
    else:
        for k in range(1,ROUNDS+1):
            seeds=[s for s in a.SEEDS if not (OUT/f'round_{s}_{k}.json').exists()]
            if not seeds:continue
            jobs=[(s,k,c) for c in sampled(seeds[0],k) for s in seeds]
            with ProcessPoolExecutor(min(16,len(os.sched_getaffinity(0)))) as pool:
                for _ in pool.map(collect,jobs):pass
            for seed in seeds:
                subprocess.run([sys.executable,__file__,str(seed),str(k)],check=True)
