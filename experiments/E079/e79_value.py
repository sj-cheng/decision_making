"""Local action values from actually evaluated branches. No privileged inputs at inference."""
import copy
import os
import sys
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

import e79_comm as m
from e79_comm import OUT, SEEDS, e

FAMILIES=(('residual','set','gru','temporal'),('terminal','pair','iql','conservative'),('tracks','next'))
KINDS=sum(FAMILIES,())
JOBS=[(kind,s) for s in SEEDS for kind in KINDS]


def labels(c,path,split,old):
    with np.load(path) as f:
        h,x,n,j=(f[k] for k in ('h','x','n','j'))
        won=bool(f['double'])
        groups=None if old else f['groups']
    assert len(h)%2==0 and np.isfinite(h).all() and np.isfinite(x).all()
    assert (j<n).all() and ((j>=0)==(n>0)).all()
    y=np.full(x.shape[:2],-1.,dtype=np.float32)
    if old:
        for g in e.read(e.OUT/'joint'/(c['case']+'.json')):
            result=np.asarray(g['captures']).reshape(2,2).T==2
            assert result[0,0]==won
            for i in (0,1):
                r=g['t']*2+i
                y[r,[j[r],g['alt'][i]]]=(result if i==0 else result.T).mean(1)
    else:
        for t,i,*ids in groups.tolist():
            result=np.array([won]+[e.read(m.branch_path(c,split,t,k))['captures']==2 for k in range(1,8)]).reshape(4,2)
            assert ids[0]==j[2*t+i] and ids[4]==j[2*t+1-i]
            y[2*t+i,ids[:4]]=result.mean(1)
            y[2*t+1-i,ids[4:]]=result.mean(0)
    assert not ((y>=0)&(np.arange(x.shape[1])[None,:]>=n[:,None])).any()
    terminal=np.zeros(len(h),np.float32)
    terminal[-2:]=1
    return h,x,n,j,y,terminal,terminal*won


def dataset(split,phase,device):
    cs=e.camp.fit.TRAIN if split=='train' else e.base.VALID
    samples=[labels(c,e.OUT/'menus'/(c['case']+'.npz'),split,True) for c in cs]
    old_len=sum(len(r[0]) for r in samples)
    if phase=='expanded':
        samples.extend(labels(c,OUT/split/'menus'/(c['case']+'.npz'),split,False) for c in m.cases(split))
    h,x,n,j,y,done,reward=[torch.from_numpy(np.concatenate(col)).to(device) for col in zip(*samples)]
    mask=torch.arange(x.size(1),device=device)[None,:]<n[:,None]
    valid=j>=0
    # A next row is the same car two rows later, only inside the same episode.
    live=done==0
    assert torch.allclose(h[:-2,-1,275][live[:-2]]+1/80,h[2:,-1,275][live[:-2]],atol=1e-5)
    paired=(y>=0).sum(1)>1
    if phase=='expanded' and split=='valid':
        paired[:old_len]=False
    idx=torch.where(paired)[0]
    chosen=torch.where(valid)[0]
    next1=torch.where(live & valid)[0]
    next3=torch.where(valid & live & live.roll(-2) & live.roll(-4))[0]
    assert len(idx)>0 and len(next3)>0
    return SimpleNamespace(h=h,x=x,n=n,j=j,y=y,mask=mask,done=done,reward=reward,
                           paired=idx,chosen=chosen,next1=next1,next3=next3)


class Value(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.arch=kind if kind in FAMILIES[0] else 'gru'
        self.state=nn.Sequential(nn.Linear(432,96),nn.LayerNorm(96),nn.SiLU())
        self.action=nn.Sequential(nn.Linear(62,96),nn.LayerNorm(96),nn.SiLU())
        if self.arch=='residual':
            self.res=nn.Sequential(nn.Linear(384,192),nn.SiLU(),nn.Linear(192,96))
        elif self.arch=='gru':
            self.memory=nn.GRU(96,96,batch_first=True)
        elif self.arch=='temporal':
            self.pos=nn.Parameter(torch.randn(1,4,96)*.02)
            self.time=nn.TransformerEncoder(nn.TransformerEncoderLayer(96,4,192,0.,batch_first=True),2)
        else:
            self.pool=nn.Linear(384,96)
        if self.arch!='residual':
            self.attn=nn.MultiheadAttention(96,4,batch_first=True)
        self.q=nn.Sequential(nn.Linear(192,128),nn.SiLU(),nn.Linear(128,2 if kind=='conservative' else 1))
        if kind=='iql':
            self.v=nn.Sequential(nn.Linear(96,96),nn.SiLU(),nn.Linear(96,1))
        if kind in FAMILIES[2]:
            self.aux=nn.Sequential(nn.Linear(192,128),nn.SiLU(),nn.Linear(128,6 if kind=='tracks' else 432))

    def encode(self,h):
        s=self.state(h)
        if self.arch=='gru':return self.memory(s)[0][:,-1]
        if self.arch=='temporal':return self.time(s+self.pos)[:,-1]
        if self.arch=='residual':return s[:,-1]+self.res(s.flatten(1))
        return self.pool(s.flatten(1))

    def features(self,h,x,mask):
        s=self.encode(h)
        u=self.action(x)
        if self.arch!='residual':
            u=u+self.attn(u,u,u,key_padding_mask=None if mask is None else ~mask,need_weights=False)[0]
        return torch.cat([s[:,None].expand_as(u),u],-1)

    def forward(self,h,x,mask=None):
        q=self.q(self.features(h,x,mask))
        return q.amin(-1) if self.kind=='conservative' else q.squeeze(-1)


def sample(ids):
    return ids[torch.randint(len(ids),(64,),device=ids.device)]


def aux_loss(net,d):
    tracks=net.kind=='tracks'
    r=sample(d.next3 if tracks else d.next1)
    z=net.aux(net.features(d.h[r],d.x[r],d.mask[r])[torch.arange(len(r),device=r.device),d.j[r]])
    if not tracks:
        return F.smooth_l1_loss(z,d.h[r+2,-1])
    future=d.h[r+6,-1,263:275].reshape(-1,2,6)
    # New camera or team observations after the decision, not simulator truth.
    seen=(future[:,:,5]>0)&(future[:,:,4]*80<2.99)
    pred=z.reshape(-1,2,3)
    return F.binary_cross_entropy_with_logits(pred[:,:,0],seen.float())+(
        (pred[:,:,1:]-future[:,:,:2]).square()*seen[:,:,None]).sum()/seen.sum().clamp_min(1)


def value_loss(net,d,target=None):
    if net.kind=='iql':
        r=sample(d.chosen)
        ar=torch.arange(len(r),device=r.device)
        with torch.no_grad():
            tq=target(d.h[r],d.x[r],d.mask[r])[ar,d.j[r]].sigmoid()
            nxt=net.v(net.encode(d.h[(r+2).clamp_max(len(d.h)-1)])).flatten().sigmoid()
            td=d.reward[r]+.99*(1-d.done[r])*nxt
        q=net(d.h[r],d.x[r],d.mask[r])[ar,d.j[r]].sigmoid()
        diff=tq-net.v(net.encode(d.h[r])).flatten().sigmoid()
        return (torch.where(diff>0,.7,.3)*diff.square()+(td-q).square()).mean()
    r=sample(d.paired)
    y=d.y[r]
    known=y>=0
    q=net.q(net.features(d.h[r],d.x[r],d.mask[r]))
    absolute=F.binary_cross_entropy_with_logits(q[known],y[known][:,None].expand_as(q[known]))
    if net.kind=='terminal':return absolute
    delta=(y[:,:,None]-y[:,None,:]).clamp_min(0)*known[:,None,:]
    z=q.mean(-1)
    pair=(F.softplus(z[:,None,:]-z[:,:,None])*delta).sum()/delta.sum().clamp_min(1)
    if net.kind=='pair':return pair
    if net.kind=='conservative':
        all_q=q.masked_fill(~d.mask[r,:,None],-1e8).logsumexp(1)
        observed=q.masked_fill(~known[:,:,None],-1e8).logsumexp(1)
        return absolute+pair+.1*(all_q-observed).mean()
    return absolute+pair


@torch.no_grad()
def validate(net,d):
    net.eval()
    scores=[]
    for r in d.paired.split(128):
        scores.append(net(d.h[r],d.x[r],d.mask[r]))
    q=torch.cat(scores)
    y=d.y[d.paired]
    assert torch.isfinite(q).all()
    known=y>=0
    best=q.masked_fill(~known,-1e8).argmax(1)
    base=d.j[d.paired]
    rows=torch.arange(len(y),device=q.device)
    pick=q.masked_fill(~d.mask[d.paired],-1e8).argmax(1)
    ordered=(y[:,:,None]>y[:,None,:])&known[:,None,:]
    correct=(q[:,:,None]>q[:,None,:])[ordered]
    assert len(correct)>0
    return dict(states=len(y),pairs=len(correct),accuracy=float(correct.float().mean()),
                gain=float((y[rows,best]-y[rows,base]).mean()),
                unseen=float((~known[rows,pick]).float().mean()),
                bce=float(F.binary_cross_entropy_with_logits(q[known],y[known])))


def train(kind,seed,tr,va,phase,smoke=False):
    torch.manual_seed(seed)
    net=Value(kind).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0003)
    def step(loss):
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step()
    if kind in FAMILIES[2]:
        for _ in range(2 if smoke else 1200):step(aux_loss(net,tr))
        opt=torch.optim.AdamW(net.parameters(),lr=.0003)
    target=copy.deepcopy(net).eval() if kind=='iql' else None
    if target is not None:target.memory.flatten_parameters()
    best=None
    dest=OUT/phase/'models'
    dest.mkdir(parents=True,exist_ok=True)
    name=f'{kind}_{seed}'
    history=[]
    for it in range(1,3 if smoke else 1801):
        net.train()
        step(value_loss(net,tr,target))
        if target is not None:
            with torch.no_grad():
                for z,v in zip(target.parameters(),net.parameters()):z.lerp_(v,.01)
        if it%100 and not smoke:continue
        metrics=validate(net,va)
        history.append(dict(step=it,**metrics))
        quality=(metrics['accuracy'],metrics['gain'],-metrics['bce'])
        if best is None or quality>best:
            best=quality
            chosen=history[-1]
            if not smoke:e.chunks.atomic(net.state_dict(),dest/(name+'.pt'))
    if not smoke:e.save(dest/(name+'.json'),dict(kind=kind,seed=seed,best=chosen,history=history))
    print(phase,name,chosen,flush=True)
    if smoke:
        r=int(va.paired[0])
        n=int(va.n[r])
        with torch.no_grad():
            z=net(va.h[r:r+1],va.x[r:r+1],va.mask[r:r+1])[0,:n]
            w=net(va.h[r:r+1],va.x[r:r+1,:n])[0]
            torch.testing.assert_close(z,w,atol=1e-5,rtol=1e-4)


if __name__=='__main__':
    torch.set_num_threads(1)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='3'
    phase=sys.argv[1]
    smoke=phase=='smoke'
    assert phase in ('smoke','archive','expanded')
    tr,va=[dataset(split,phase,'cuda') for split in ('train','valid')]
    print('training and validation rows',len(tr.h),len(va.h),'branch rows',len(tr.paired),len(va.paired))
    jobs=JOBS[:len(KINDS)] if smoke else JOBS[int(sys.argv[2])::int(sys.argv[3])]
    for kind,seed in jobs:
        if not (OUT/phase/'models'/f'{kind}_{seed}.json').exists():
            train(kind,seed,tr,va,phase,smoke)
