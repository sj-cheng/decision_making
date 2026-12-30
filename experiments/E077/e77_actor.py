"""E77 local policies. Keep unlabelled menu actions available at training and deployment."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

import numpy as np
import torch
from torch.nn import functional as F
import e76_networks as e

from experiment_paths import output as experiment_output

OUT = experiment_output("E077", historical=True)
SEEDS = (771, 772, 773)
KINDS = ('teacher', 'outcome')
MODELS = OUT/'actor/models'


def prepare():
    excluded = {c['map_hash'] for path in [e.OUT/'development/cases.json', e.OUT/'blind/cases.json',
                e.prior.OUT/'cases.json', e.b.OUT/'cases.json'] for c in e.read(path)}
    manifest = {}
    for split, seed in [('development',770101), ('blind',770102)]:
        cs = e.b.cases(OUT/split, seed, 20, 'e77'+split[0], excluded, starts_per_layout=10)
        hashes = {c['map_hash'] for c in cs}
        assert len(cs)==200 and len(hashes)==20 and len({c['case'] for c in cs})==200
        assert not hashes.intersection(excluded)
        for c in cs:
            assert e.b.map_key(e.read(Path(c['path']))['map']) == c['map_hash']
        excluded.update(hashes)
        manifest[split] = len(cs)
    e.save(OUT/'protocol.json',dict(cases=manifest, seeds=SEEDS, case_generation='20 new maps x 10 starts per split',
           actor='same GRU and teacher CE, outcome adds observed branch preferences, validation only checkpoint selection',
           baseline='set8 and geometric reuse8',device='physical GPU 3',max_logical_cpus=96))


def data(cases,device):
    hs,xs,ns,ts,pairs=[],[],[],[],[]
    for c in cases:
        with np.load(e.OUT/'menus'/(c['case']+'.npz')) as f:
            h,x,n,t=(f[key] for key in ('h','x','n','teacher'))
        valid=(n>1)&(t>=0)
        assert np.all(t[valid]<n[valid]) and np.isfinite(x).all() and np.isfinite(h).all()
        indices=valid.cumsum()-1+sum(len(v) for v in ns)
        for g in e.read(e.OUT/'joint'/(c['case']+'.json')):
            # Source enumerates (self changed, peer changed) as (0,0),(1,0),(0,1),(1,1).
            win=(np.asarray(g['captures']).reshape(2,2).T==2).astype(int)
            for i in range(2):
                r=2*g['t']+i
                alt=g['alt'][i]
                assert valid[r] and 0<=alt<n[r] and alt!=t[r]
                # When the peer's move is unknown use only unambiguous preferences.
                delta=np.diff(win if i==0 else win.T,axis=0)[0]
                if delta.min()*delta.max()<0 or not delta.any():
                    continue
                good,bad=(alt,t[r]) if delta.sum()>0 else (t[r],alt)
                pairs.append((indices[r],good,bad))
        for arr,store in [(h,hs),(x,xs),(n,ns),(t,ts)]:
            store.append(arr[valid])
    assert len(pairs)>0
    return [torch.as_tensor(np.concatenate(arr),device=device) for arr in (hs,xs,ns,ts)]+[torch.tensor(pairs,device=device)]


def logits(net,h,x,n,ix):
    mask=torch.arange(x.shape[1],device=x.device)[None]<n[ix,None]
    return net(h[ix],x[ix],mask)


def loss(net,batch,kind,ix,pi):
    h,x,n,t,pairs=batch
    z=logits(net,h,x,n,ix)
    imitation=F.cross_entropy(z,t[ix])
    idx,good,bad=pairs[pi].T
    v=logits(net,h,x,n,idx)
    rows=torch.arange(len(idx),device=v.device)
    diff=v[rows,good]-v[rows,bad]
    pref=F.softplus(-diff).mean()
    return imitation+(pref if kind=='outcome' else 0),imitation,pref


def fit(kind,seed):
    assert kind in KINDS and seed in SEEDS
    if __import__('os').environ.get('CUDA_VISIBLE_DEVICES')!='3':raise ValueError('use physical GPU 3')
    tag=f'{kind}_{seed}'
    done=OUT/'actor/fits'/(tag+'.json')
    if done.exists() and (MODELS/(tag+'.pt')).exists():return
    cs=e.camp.fit.TRAIN
    vs=e.base.VALID
    assert not {c['case'] for c in cs}.intersection(c['case'] for c in vs)
    tr,va=[data(rows,'cuda') for rows in (cs,vs)]
    torch.manual_seed(seed)
    net=e.RankNet('gru').cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0003)
    MODELS.mkdir(parents=True,exist_ok=True)
    rng=torch.Generator(device='cuda').manual_seed(77001)
    valid_ix=torch.randint(len(va[0]),(1024,),device='cuda',generator=rng)
    valid_pi=torch.arange(len(va[-1]),device='cuda')
    best=float('inf')
    for step in range(1,1801):
        ix=torch.randint(len(tr[0]),(64,),device='cuda')
        pi=torch.randint(len(tr[-1]),(32,),device='cuda')
        net.train()
        val=loss(net,tr,kind,ix,pi)[0]
        opt.zero_grad();val.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True);opt.step()
        if step%100==0 or step==1:
            net.eval()
            with torch.inference_mode():
                score,ce,pref=loss(net,va,kind,valid_ix,valid_pi)
            if float(score)<best:
                best=float(score)
                e.chunks.atomic(net.state_dict(),MODELS/(tag+'.pt'))
            log=dict(step=step,best=best,validation_ce=float(ce),validation_pair_loss=float(pref),
                     train_rows=len(tr[0]),train_pairs=len(tr[-1]),valid_pairs=len(va[-1]))
            e.save(OUT/'actor/training'/(tag+'.json'),log)
    e.save(done,log)


class Actor(e.Driver):
    def __init__(self,c,tag,sample=False):
        super().__init__(c,8,sample=sample)
        self.tag=tag
        self.independent_actions=True
        self.net=e.RankNet('gru')
        self.net.load_state_dict(torch.load(MODELS/(tag+'.pt'),map_location='cpu',weights_only=True))
        self.net.eval()


if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='fit':fit(sys.argv[2],int(sys.argv[3]))
