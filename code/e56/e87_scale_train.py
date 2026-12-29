"""E87 streaming imitation on the deterministic prefix of verified joint-expert games."""
import fcntl
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from e87_scale_collect import OUT,COUNT,PROTOCOL,EP,SEED,SRC,sim,b2,read,sha
from e87_full_train import team_loss

ARMS=('A1','A2','A3','A4')
SEEDS=(771,772,773)
BATCH=64
STAGES=[(n,n*3) for n in [50,*range(100,COUNT+1,100)]]+[(COUNT,k) for k in range(16000,50001,1000)]
RATES={'A1':.00003,'A2':.0004,'A3':.0004,'A4':.0004}


def save_pt(path,value):
    tmp=path.with_suffix('.tmp')
    torch.save(value,tmp)
    tmp.replace(path)


class Replay:
    def __init__(self,device,capacity=COUNT):
        self.device=device
        self.games=0
        self.rows=0
        self.wins=0
        self.frames=torch.empty(capacity*80,2,432,device=device)
        self.future=torch.empty(capacity*80,4,2,device=device)
        self.boxes=torch.empty(capacity,32,2,2,device=device)
        self.success=torch.empty(capacity,device=device)
        self.index=torch.empty(capacity,2,dtype=torch.long,device=device)
        self.lag=torch.arange(3,-1,-1,device=device)
        self.records=[]

    def append(self,c,base):
        folder=EP/c['case']
        s=read(folder/'run.json')['summary']
        assert (s['protocol'],s['case'],s['map_hash'],s['case_seed'],s['checkpoint_sha256'])==(
            PROTOCOL,c['case'],c['map_hash'],c['seed'],base)
        assert sha(folder/'data.npz')==s['data_sha256']
        with np.load(folder/'data.npz',allow_pickle=False) as a:
            frame,pos,boxes=a['frame'],a['positions'],a['boxes']
        n=s['cycles']
        win=len(s['events'])==2
        assert n==80 or win
        assert frame.shape==(n,2,432) and pos.shape==(n+1,4,2)
        np.testing.assert_allclose(frame[:,:,256:258]*10,pos[:-1,2:],rtol=0,atol=3e-6)
        # For victories retain the short final approach. For timeouts omit right-censored labels.
        count=n if win else n-4
        target=pos[np.minimum(np.arange(count)+4,n)]
        assert count>0 and np.isfinite(frame).all() and np.isfinite(target).all()
        idx=self.games
        dest=slice(self.rows,self.rows+count)
        self.frames[dest].copy_(torch.from_numpy(frame[:count]))
        self.future[dest].copy_(torch.from_numpy(target))
        self.boxes[idx].fill_(100.)
        self.boxes[idx,:len(boxes)].copy_(torch.from_numpy(boxes))
        self.success[idx]=float(win)
        self.index[idx]=torch.tensor([self.rows,count],device=self.device)
        self.records.append((s['data_sha256'],win))
        self.rows+=count
        self.games+=1
        self.wins+=int(win)

    def batch(self,ids,frac):
        starts,lengths=self.index[ids].unbind(-1)
        t=torch.minimum((lengths*frac).long(),lengths-1)
        # As at inference, missing past frames use the current frame from the same episode.
        row=starts+t
        idx=row[:,None]-self.lag*(t[:,None]>=self.lag)
        x=self.frames[idx].transpose(1,2)
        pose=x[:,:,-1,256:258]*10
        future=self.future[row]
        y=future[:,2:]-pose
        return x.flatten(0,1),y,pose,self.boxes[ids],future[:,:2],self.success[ids]


def objective(arm,pred,y,pose,boxes,enemy,success):
    if arm=='A4':
        return team_loss(pred,y,pose,boxes,enemy,success)
    err=F.smooth_l1_loss(pred,y,reduction='none').mean((1,2))
    weight=1+2*success if arm=='A3' else torch.ones_like(success)
    return (err*weight).sum()/weight.sum()


def initialize(device):
    models={}
    opts={}
    for seed in SEEDS:
        for arm in ARMS:
            torch.manual_seed(seed)
            net=sim.actor(seed)[0] if arm=='A1' else sim.build('A4')
            k=f'{arm}_{seed}'
            models[k]=net.train().to(device)
            opts[k]=torch.optim.AdamW(net.parameters(),lr=RATES[arm],weight_decay=.01,fused=True)
    return models,opts


def stage(replay,models,opts,last_n,last_step,step):
    count=replay.games
    losses={key:[] for key in models}
    chunks=step-last_step
    for seed in SEEDS:
        generator=torch.Generator(device=replay.device).manual_seed(seed*1000000+step)
        ids=torch.randint(count,(chunks,BATCH),device=replay.device,generator=generator)
        if 0<last_n<count:
            ids[:,:BATCH//2]=torch.randint(last_n,count,(chunks,BATCH//2),device=replay.device,generator=generator)
        fractions=torch.rand((chunks,BATCH),device=replay.device,generator=generator)
        for j in range(chunks):
            x,*labels=replay.batch(ids[j],fractions[j])
            for arm in ARMS:
                key=f'{arm}_{seed}'
                model,opt=models[key],opts[key]
                opt.zero_grad(set_to_none=True)
                pred=model(x).reshape(-1,2,2)
                loss=objective(arm,pred,*labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
                losses[key].append(loss.detach())
            if j%100==99:
                if not torch.isfinite(torch.stack([v[-1] for v in losses.values() if v])).all():
                    raise FloatingPointError('non-finite training loss')
                b2.write(OUT/'batch.json',dict(time=time.time(),seed=seed,step=last_step+j+1,
                                                games=count,stage_end=step))
    scores={k:float(torch.stack(v).mean()) for k,v in losses.items()}
    assert all(np.isfinite(list(scores.values())))
    for m in models.values():
        assert torch.stack([p.isfinite().all() for p in m.parameters()]).all()
    return scores


def run():
    expert=read(OUT/'teacher.json')
    assert expert['schedule']==sha(OUT/'schedule.json')
    schedule=read(OUT/'schedule.json')['cases']
    manifest=dict(arms=list(ARMS),seeds=list(SEEDS),stages=STAGES,batch_pairs=BATCH,rates=RATES,
                  source=sha(OUT/'teacher.json'),models={str(s):sim.actor(s)[1] for s in SEEDS},
                  hashes={p:sha(SRC/p) for p in ('e87_scale_train.py','e87_full_train.py','e86_fit.py','e85_offline.py')})
    path=OUT/'training.json'
    if path.exists():
        assert read(path)==dict(manifest,stages=[list(k) for k in STAGES])
    else:
        b2.write(path,manifest)
    assert torch.cuda.is_available()
    torch.cuda.set_per_process_memory_fraction(.19,0)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    replay=Replay('cuda')
    models,opts=initialize('cuda')
    resume=OUT/'resume.pt'
    last_n=last_step=0
    if resume.exists():
        ck=torch.load(resume,map_location='cpu',weights_only=True)
        assert ck['manifest']==sha(path)
        last_n,last_step=ck['games'],ck['step']
        for c in schedule[:last_n]:
            replay.append(c,expert['checkpoint'])
        assert ck['sources']==replay.records
        for k in models:
            models[k].load_state_dict(ck['net'][k])
            opts[k].load_state_dict(ck['opt'][k])
        del ck
    def status(phase,**kw):
        info=dict(time=time.time(),phase=phase,steps_per_model=last_step,models=len(models),
                  total_steps=50000,games=replay.games,wins=replay.wins,pairs=replay.rows,
                  device=torch.cuda.get_device_name(),**kw)
        b2.write(OUT/'fit_progress.json',info)
        print(time.ctime(),info,flush=True)
    for n,step in STAGES:
        if step<=last_step:
            continue
        status('waiting',next_games=n)
        while True:
            progress=read(OUT/'collect_progress.json')
            if progress['ready']>=n:
                break
            if time.time()-progress['time']>1800:
                raise RuntimeError('collection stalled')
            time.sleep(5)
        for c in schedule[last_n:n]:
            replay.append(c,expert['checkpoint'])
        status('training',target_step=step)
        scores=stage(replay,models,opts,last_n,last_step,step)
        if step in (3000,15000,50000):
            folder=OUT/f'step_{step}'
            folder.mkdir(exist_ok=True)
            digests={}
            for key,net in models.items():
                p=folder/(key+'.pt')
                save_pt(p,dict(net={k:v.cpu() for k,v in net.state_dict().items()},model=key,step=step,games=n))
                digests[key]=sha(p)
            b2.write(folder/'checkpoints.json',digests)
        save_pt(resume,dict(manifest=sha(path),net={k:m.state_dict() for k,m in models.items()},
                            opt={k:o.state_dict() for k,o in opts.items()},step=step,games=n,
                            sources=replay.records))
        last_n,last_step=n,step
        b2.write(OUT/'losses'/f'{step}.json',dict(step=step,games=n,losses=scores))
        status('checkpoint',losses=scores)
    status('complete')


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    (OUT/'losses').mkdir(exist_ok=True)
    with (OUT/'fit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
