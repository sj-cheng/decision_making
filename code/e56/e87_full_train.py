"""Fine-tune all A4 layers on matched point, disc and team examples."""
import fcntl
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from e87_full_data import OUT, SRC, SCREEN, pilot, teacher, sim, read, sha, b2

ARMS=('point','disc','team')
CONFIG=dict(steps=400,pairs=64,lr=3.e-5,weight_decay=.01,seed=870402,
            success_weight=3.,relative=.25,clearance=.5,margin=.05)


def load_data(arm,train,device):
    parts=[]
    meta=[]
    for c in train:
        if arm=='point':
            with np.load(pilot.archive(c),allow_pickle=False) as z:
                h=z['h']
        else:
            path=teacher(pilot.key(c))
            h=np.load(path/'observations.npy',allow_pickle=False)
        # Both E86 controls use exactly the historical four-step label.
        x,y=pilot.samples(h)
        if arm=='team':
            s=read(path/'run.json')['summary']
            with np.load(path/'motion.npz',allow_pickle=False) as z:
                positions=z['history'][::100,:,0]
                boxes=z['boxes']
            # Supervise all remaining steps only for games ending in a double.
            # Timeouts keep their full-horizon labels to avoid learning to stop at 80.
            win=len(s['events'])==2
            n=s['cycles'] if win else len(x)//2
            x=h[:2*n]
            t=np.arange(n)
            last=positions[np.minimum(t+4,s['cycles'])]
            y=(last[:,2:]-positions[:n,2:]).reshape(-1,2)
            np.testing.assert_allclose(y[:max(len(h)-8,0)],pilot.samples(h)[1],atol=4e-6)
            post=(x[:,-1,276].reshape(-1,2)==1).all(axis=1)
            meta.append((boxes,last[:,:2],post & win))
        parts.append((x,y))
    lengths=np.array([len(x)//2 for x,y in parts])
    if np.min(lengths)<=0:
        raise ValueError('empty paired game')
    tensor=lambda a:torch.as_tensor(a,dtype=torch.float32,device=device)
    inputs=tensor(np.concatenate([p[0] for p in parts])).reshape(-1,2,4,432)
    labels=tensor(np.concatenate([p[1] for p in parts])).reshape(-1,2,2)
    assert torch.isfinite(inputs).all() and torch.isfinite(labels).all()
    extras=None
    if meta:
        size=max(1,max(len(v[0]) for v in meta))
        padded=np.full((len(meta),size,2,2),100.,dtype=np.float32)
        for i,(boxes,_,_) in enumerate(meta):
            padded[i,:len(boxes)]=boxes
        extras=(tensor(padded),tensor(np.concatenate([v[1] for v in meta])),
                tensor(np.concatenate([v[2] for v in meta])))
    return inputs,labels,lengths,extras


def team_loss(pred,truth,pose,boxes,evaders,closing):
    # Joint targets are training signals only. Each forward pass sees one car's history.
    ends=pose+pred
    rel=F.smooth_l1_loss(pred[:,0]-pred[:,1],truth[:,0]-truth[:,1],reduction='none').mean(1)
    err=F.smooth_l1_loss(pred,truth,reduction='none').mean((1,2))
    weights=1+(CONFIG['success_weight']-1)*closing
    # Signed distances to axis-aligned obstacles, the planning boundary and other cars.
    low,high=boxes.unbind(-1)
    delta=(ends[:,:,None]-.5*(low+high)[:,None]).abs()-.5*(high-low)[:,None]
    signed=delta.relu().norm(dim=-1)+delta.amax(-1).clamp_max(0)
    margin=CONFIG['margin']
    static=(.30+margin-signed.amin(-1)).relu().square().mean(1)
    wall=(ends.abs()-9.).relu().square().sum((1,2))
    peer=(.60+margin-(ends[:,0]-ends[:,1]).norm(dim=-1)).relu().square()
    other=(.60+margin-(ends[:,:,None]-evaders[:,None]).norm(dim=-1)).relu().square().sum((1,2))
    return ((err+CONFIG['relative']*rel)*weights).sum()/weights.sum()+ \
           CONFIG['clearance']*(static+peer+other+wall).mean()


def fit(arm,seed,data,base):
    h,y,lengths,extras=data
    torch.manual_seed(seed)
    net,digest=sim.actor(seed)
    assert digest==base
    net.to(h.device).train()
    assert all(p.requires_grad for p in net.parameters())
    optimizer=torch.optim.AdamW(net.parameters(),lr=CONFIG['lr'],weight_decay=CONFIG['weight_decay'])
    rng=np.random.default_rng(CONFIG['seed']+seed)
    offsets=np.cumsum(lengths)-lengths
    losses=[]
    for step in range(1,CONFIG['steps']+1):
        game=rng.integers(len(lengths),size=CONFIG['pairs'])
        row=offsets[game]+(lengths[game]*rng.random(len(game))).astype(int)
        i=torch.as_tensor(row,device=h.device)
        x=h[i]
        goal=net(x.flatten(0,1)).reshape(-1,2,2)
        if extras is not None:
            boxes,enemy,closing=extras
            loss=team_loss(goal,y[i],x[:,:,-1,256:258]*10.,boxes[game],enemy[i],closing[i])
        else:
            loss=F.smooth_l1_loss(goal,y[i])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.detach())
        if step%100==0:
            print(time.ctime(),arm,seed,step,float(torch.stack(losses[-100:]).mean()),flush=True)
    net.cpu().eval()
    before,_=sim.actor(seed)
    changes={k:float((v-before.state_dict()[k]).norm()) for k,v in net.state_dict().items()}
    assert all(np.isfinite(v) and v>0 for v in changes.values())
    checkpoint=OUT/'models'/f'{arm}_{seed}.pt'
    tmp=checkpoint.with_suffix('.tmp')
    torch.save(dict(net=net.state_dict(),arm=arm,seed=seed,base=base),tmp)
    tmp.replace(checkpoint)
    result=dict(arm=arm,seed=seed,base=base,steps=CONFIG['steps'],rows=2*len(h),
                changes=changes,sha256=sha(checkpoint))
    b2.write(checkpoint.with_suffix('.json'),result)
    return result


def run():
    manifest=read(OUT/'data_manifest.json')
    old=read(SCREEN/'manifest.json')
    train=sorted(pilot.cases('train'),key=pilot.key)
    assert [pilot.key(c) for c in train]==manifest['keys']
    assert all(sha(pilot.archive(c))==manifest['point'][pilot.key(c)] for c in train)
    setup=dict(script=sha(Path(__file__)),sources=sha(OUT/'data_manifest.json'),
               seeds=list(b2.SEEDS),base=old['models'],config=CONFIG,arms=list(ARMS))
    stamp=OUT/'training.json'
    if stamp.exists():
        assert read(stamp)==setup
    else:
        b2.write(stamp,setup)
    (OUT/'models').mkdir(exist_ok=True)
    device='cuda' if torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>2500*1024**2 else 'cpu'
    print(time.ctime(),device,flush=True)
    if device=='cuda':
        torch.backends.cudnn.deterministic=True
        torch.backends.cudnn.benchmark=False
    done={}
    def progress(phase):
        b2.write(OUT/'fit_progress.json',dict(phase=phase,time=time.time(),device=device,
                 completed=len(done),total=9,models=done))
    for arm in ARMS:
        if arm=='disc':
            progress('waiting_for_data')
            while True:
                state=read(OUT/'data_progress.json')
                if state['failed'] or (state['completed']<200 and time.time()-state['time']>900):
                    raise RuntimeError('incomplete training panel')
                if state['completed']==200:
                    break
                time.sleep(5)
            sources={}
            for c in train:
                key=pilot.key(c)
                folder=teacher(key)
                s=read(folder/'run.json')['summary']
                assert (s['case'],s['map_hash'],s['checkpoint_sha256'],s['controller'])==(
                    c['case'],c['map_hash'],manifest['base'],'refine05')
                pilot.check_teacher(folder,s)
                sources[key]=[s['observation_sha256'],sha(folder/'motion.npz'),sha(folder/'run.json')]
            stamp=OUT/'disc_sources.json'
            if stamp.exists():
                assert read(stamp)==sources
            else:
                b2.write(stamp,sources)
        progress('training_'+arm)
        data=load_data(arm,train,device)
        for seed in b2.SEEDS:
            key=f'{arm}_{seed}'
            path=OUT/'models'/f'{key}.json'
            if not path.exists():
                fit(arm,seed,data,old['models'][str(seed)])
            entry=read(path)
            assert entry['sha256']==sha(path.with_suffix('.pt')) and entry['base']==old['models'][str(seed)]
            done[key]=entry['sha256']
            progress('training_'+arm)
        del data
    progress('complete')


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with (OUT/'fit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
