"""Fixed local execution policy, trained with either a local or a two-view critic."""
import fcntl
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

import e79_comm as m
from e79_comm import e,a,RL,MAIN,SEEDS
from e79_batch import batch

ROUNDS=6
MODES=('local','team')


def checkpoint(mode,seed,k):
    return RL/f'{mode}_{seed}_{k}.pt'


def actors(c,mode,seed,k,sample):
    ps={i:a.Actor(c,f'teacher_{seed}',sample=sample) for i in (0,1)}
    if k:
        state=torch.load(checkpoint(mode,seed,k),map_location='cpu',weights_only=True)
        for p in ps.values():
            p.net.load_state_dict(state['actor'])
    return ps


def starts(k):
    cases=m.cases('train')
    return [cases[i] for i in np.random.default_rng(79090+k).choice(len(cases),48,replace=False)]


def archive(mode,seed,k,c):
    # Both critics start from the same policy and use the exact same first rollout.
    return RL/'samples'/f'{"init" if k==1 else mode}_{seed}_{k}'/(c['case']+'.npz')


def rollout(job):
    mode,seed,k,c=job
    path=archive(mode,seed,k,c)
    if path.exists():return
    ps=actors(c,mode,seed,k-1,True)
    torch.manual_seed(c['seed']+seed*8+k)
    tr=m.run(c,MAIN,ps)
    won=e.base.geometry.outcome(tr)['captures']==2
    ret=float(won)*.99**np.arange(len(tr['logs'])-1,-1,-1,dtype=np.float32)
    e.archive(path,m.records(ps),ret=np.repeat(ret,2))


def update(mode,seed,k,arrays,smoke=False):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='3':raise RuntimeError('GPU 3 only')
    torch.manual_seed(seed+k)
    net=e.RankNet('gru').cuda()
    critic=nn.Sequential(nn.Linear(e.base.STATE_DIM*(1 if mode=='local' else 2),128),
                         nn.SiLU(),nn.Linear(128,1)).cuda()
    if k==1:
        net.load_state_dict(torch.load(a.MODELS/f'teacher_{seed}.pt',map_location='cpu',weights_only=True))
    else:
        state=torch.load(checkpoint(mode,seed,k-1),map_location='cpu',weights_only=True)
        net.load_state_dict(state['actor'])
        critic.load_state_dict(state['critic'])
    h,x,n,j,lp,ret=[torch.from_numpy(arr).cuda() for arr in arrays]
    obs=h[:,-1]
    if mode=='team':
        obs=obs.reshape(-1,2*e.base.STATE_DIM).repeat_interleave(2,0)
    valid=torch.where((n>1)&(j>=0))[0]
    assert len(valid)>1 and (j[valid]<n[valid]).all()
    params=[*net.parameters(),*critic.parameters()]
    opt=torch.optim.AdamW(params,lr=.0001)
    with torch.no_grad():
        for ix in valid.split(256):
            z=a.logits(net,h,x,n,ix)
            replay=torch.distributions.Categorical(logits=z).log_prob(j[ix])
            torch.testing.assert_close(replay,lp[ix].float(),rtol=2e-4,atol=2e-4)
        adv=ret-critic(obs).flatten()
        adv=(adv-adv[valid].mean())/adv[valid].std().clamp_min(.01)
    for _ in range(4):
        for ix in valid[torch.randperm(len(valid),device='cuda')].split(128):
            dist=torch.distributions.Categorical(logits=a.logits(net,h,x,n,ix))
            ratio=(dist.log_prob(j[ix])-lp[ix]).exp()
            pg=torch.minimum(ratio*adv[ix],ratio.clamp(.8,1.2)*adv[ix])
            loss=-pg.mean()+.5*F.mse_loss(critic(obs[ix]).flatten(),ret[ix])-.01*dist.entropy().mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params,.5,error_if_nonfinite=True)
            opt.step()
    if not smoke:
        e.chunks.atomic(dict(actor=net.state_dict(),critic=critic.state_dict()),checkpoint(mode,seed,k))
        e.save(RL/f'{mode}_{seed}_{k}.json',dict(episodes=48,decisions=int(len(valid)),loss=float(loss)))


def train(k):
    for seed in SEEDS:
        for mode in MODES:
            data=[[] for _ in range(6)]
            for c in starts(k):
                with np.load(archive(mode,seed,k,c)) as f:
                    for dest,key in zip(data,'h x n j lp ret'.split()):
                        dest.append(f[key])
            update(mode,seed,k,[np.concatenate(v) for v in data])
            print(mode,seed,k,'trained')


def evaluate(job):
    mode,seed,c=job
    ps=actors(c,mode,seed,0 if mode=='il' else ROUNDS,False)
    m.evaluate(c,f'{mode}_{seed}',MAIN,ps)


def smoke():
    c=m.cases('valid')[0]
    ps=actors(c,'local',771,0,True)
    tr=m.run(c,MAIN,ps,5)
    rows=m.records(ps)
    assert len(rows)==2*len(tr['logs'])
    h,x,n,_,j,lp=map(np.asarray,zip(*(e.packed(r) for r in rows)))
    for mode in MODES:
        update(mode,771,1,[h,x,n,j,lp,np.zeros(len(j),np.float32)],True)
    print('PPO log probability replay and gradient checks OK')


def campaign():
    RL.mkdir(exist_ok=True)
    with (RL/'lock').open('a') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0))) as pool:
            for k in range(1,ROUNDS+1):
                if all(checkpoint(mode,seed,k).exists() for mode in MODES for seed in SEEDS):continue
                jobs=[(mode,seed,k,c) for c in starts(k) for seed in SEEDS for mode in (MODES if k>1 else MODES[:1])]
                batch(pool,rollout,jobs,f'ppo{k}')
                subprocess.run([sys.executable,'-u',__file__,str(k)],check=True)
            jobs=[(mode,seed,c) for c in m.cases('test') for seed in SEEDS for mode in ('il',*MODES)]
            batch(pool,evaluate,jobs,'ppo_test')


if __name__=='__main__':
    torch.set_num_threads(1)
    if len(sys.argv)==1:campaign()
    elif sys.argv[1]=='smoke':smoke()
    else:train(int(sys.argv[1]))
