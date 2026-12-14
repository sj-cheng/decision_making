"""E80 stage E. No rollout or training before the ABCD completion audit."""
import sys
import os
import fcntl
import time
import subprocess
from concurrent.futures import ProcessPoolExecutor,as_completed
from torch import nn
from torch.nn import functional as F

from e80_common import OUT,SEEDS,e,a,m,torch,np,device,step
from e80_d import MotionActor
from e80_b import Team
from e80_c import Predictor
import e79_rl as old

ROOT=OUT/'E'
MODES=range(1,13)
CF=(5,6,12)
REUSE={2:'local',3:'team',7:'local',8:'team'}


def final_k(method):
    if method==1:return 0
    return 6 if method<=6 else 24


def ckpt(method,s,k):
    if method in REUSE and k==6:return old.checkpoint(REUSE[method],s,6)
    return ROOT/'checkpoints'/f'E{method}_{s}_{k}.pt'


def policy(method):
    if method==6:return MotionActor('predict')
    return e.RankNet('transformer' if method==10 else 'gru')


def load(path):
    return torch.load(path,map_location='cpu',weights_only=True)


def actor(method,s,k):
    pi=policy(method)
    if k or method in (1,10):state=load(ckpt(method,s,k))['actor']
    elif method==6:state=load(OUT/'D'/f'predict_{s}.pt')
    else:state=load(a.MODELS/f'teacher_{s}.pt')
    pi.load_state_dict(state)
    return pi.eval()


def planners(c,method,s,k,sample):
    ps={i:m.planner(c) for i in range(2)}
    for p in ps.values():
        p.independent_actions=True
        p.sample=sample
        p.tag=f'E{method}_{s}'
        p.net=actor(method,s,k)
    return ps


def archive(method,s,k,c):
    # Identical GRU actors, starts and sampling seeds in the first round.
    if k==1 and method in (4,5,9,11,12):return old.archive('local',s,1,c)
    return ROOT/'samples'/f'E{method}_{s}_{k}'/(c['case']+'.npz')


def rollout(task):
    method,s,k,c=task
    path=archive(method,s,k,c)
    if path.exists():return
    ps=planners(c,method,s,k-1,True)
    torch.manual_seed(c['seed']+s*8+k)
    tr=m.run(c,2,ps)
    win=e.base.geometry.outcome(tr)['captures']==2
    ret=float(win)*.99**np.arange(len(tr['logs'])-1,-1,-1,dtype=np.float32)
    e.archive(path,m.records(ps),ret=ret.repeat(2))


def eval_folder(method,s):
    if method in (2,3):return m.OUT/'results'/f'{REUSE[method]}_{s}_p2'
    return ROOT/'results'/f'E{method}_{s}'


def evaluate(task):
    method,s,c=task
    path=eval_folder(method,s)/(c['case']+'.json')
    if path.exists():return
    assert method not in (2,3)
    tr=m.run(c,2,planners(c,method,s,final_k(method),False))
    latency=[r['sensor_stats'][i]['local_decision_ms']+r['sensor_stats'][i]['message_ms']+v['executor_ms']
             for r in tr['logs'] for i,v in r['minco'].items()]
    assert np.isfinite(latency).all()
    e.save(path,dict(case=c['case'],layout=c['layout'],latency=latency,**e.base.geometry.outcome(tr)))


class HistoryValue(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru=nn.GRU(864,128,batch_first=True)
        self.head=nn.Linear(128,1)

    def forward(self,h):
        return self.head(self.gru(h)[0][:,-1])


def critic(method):
    if method in CF:return Team('contribution')
    if method==9:return HistoryValue()
    width=432 if method==7 else 864+(63 if method==4 else 0)
    return nn.Sequential(nn.Linear(width,128),nn.SiLU(),nn.Linear(128,1))


def paired(h,x,j,r,method):
    partner=r^1
    ok=(j[partner]>=0)
    peer=x[partner,j[partner].clamp_min(0)]*ok[:,None]
    if method in CF:return (h[r],h[partner],x[r],peer[:,None])
    if method==7:return h[r,-1]
    if method==9:return torch.cat([h[r],h[partner]],-1)
    if method==4:return torch.cat([h[r,-1],h[partner,-1],peer,ok[:,None].float()],1)
    return h[:,-1].reshape(-1,864)[r//2]


def fit(method,s,k,arrays,dev,check=False):
    torch.manual_seed(s+k)
    net=actor(method,s,k-1).to(dev)
    value=critic(method).to(dev)
    if k>1:value.load_state_dict(load(ckpt(method,s,k-1))['critic'])
    elif method in CF and not check:
        # Only initialize from an offline critic if its conditional choices beat geometry.
        info=e.read(OUT/'B'/f'contribution_{s}.json')
        if info['gain']>0 and info['accuracy']>.521284:
            value.load_state_dict(load(OUT/'B'/f'contribution_{s}.pt'))
    # E6 keeps an auxiliary peer forecast objective during joint policy optimization.
    forecast=None
    if method==6:
        forecast=Predictor('attention').to(dev).eval()
        if not check:forecast.load_state_dict(load(OUT/'C'/f'attention_{s}.pt'))
        forecast.requires_grad_(False)
    h,x,n,j,lp,ret,teacher=[torch.as_tensor(v,device=dev) for v in arrays]
    assert len(h)%2==0 and (n<=8).all()
    x=x[:,:8].contiguous()
    valid=torch.where((n>=2)&(j>=0))[0]
    assert len(valid)>1 and (j[valid]<n[valid]).all() and (teacher[valid]>=0).all()
    mask=torch.arange(8,device=dev)[None,:]<n[:,None]
    def dist(r):
        return torch.distributions.Categorical(logits=net(h[r],x[r],mask[r]))
    with torch.no_grad():
        for r in valid.split(128):
            torch.testing.assert_close(dist(r).log_prob(j[r]),lp[r].float(),atol=4e-4,rtol=4e-4)
    vo=torch.optim.AdamW(value.parameters(),lr=.0001)
    po=torch.optim.AdamW(net.parameters(),lr=.0001)
    def prediction(r):
        u=paired(h,x,j,r,method)
        if method in CF:return value(*u).squeeze(-1).sigmoid()
        return value(u).flatten()
    def selected(v,r):
        return v.gather(1,j[r,None]).flatten() if method in CF else v
    def fit_value():
        for r in valid[torch.randperm(len(valid),device=dev)].split(128):
            loss=F.mse_loss(selected(prediction(r),r),ret[r])
            if not check:step(value,vo,loss)
            else:loss.backward()
    # Counterfactual values are fitted to on-policy returns for both possible actor roles.
    if method in CF:
        for _ in range(1 if check else 4):fit_value()
    with torch.no_grad():
        adv=torch.zeros_like(ret)
        for r in valid.split(128):
            v=prediction(r)
            if method in CF:
                baseline=(dist(r).probs*v).sum(1)
                # E5 uses sampled return. E12 uses the selected action value (COMA).
                adv[r]=(selected(v,r) if method==12 else ret[r])-baseline
            else:adv[r]=ret[r]-v
        adv=(adv-adv[valid].mean())/adv[valid].std().clamp_min(.01)
    for _ in range(1 if method==12 or check else 4):
        if method not in CF:fit_value()
        for r in valid[torch.randperm(len(valid),device=dev)].split(128):
            p=dist(r)
            logp=p.log_prob(j[r])
            ratio=(logp-lp[r]).exp()
            pg=logp*adv[r] if method==12 else torch.minimum(ratio*adv[r],ratio.clamp(.8,1.2)*adv[r])
            loss=-pg.mean()-.01*p.entropy().mean()
            if method==11:loss=loss-.25*p.log_prob(teacher[r]).mean()
            if forecast is not None:
                with torch.no_grad():target=forecast(h[r])[0].flatten(1)
                pred=net.scores(h[r],x[r],mask[r])[1]
                loss=loss+.1*(F.smooth_l1_loss(pred,target,reduction='none').mean(1)*h[r,-1,262]).mean()
            po.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),.5,error_if_nonfinite=True)
            if not check:po.step()
    if not check:
        e.chunks.atomic(dict(actor=net.state_dict(),critic=value.state_dict()),ckpt(method,s,k))
        e.save(ROOT/'updates'/f'E{method}_{s}_{k}.json',dict(episodes=48,decisions=len(valid),loss=float(loss.detach())))


def samples(method,s,k,limit=None):
    data=[[] for _ in range(7)]
    for c in old.starts(k)[:limit]:
        with np.load(archive(method,s,k,c)) as f:
            for dest,key in zip(data,'h x n j lp ret teacher'.split()):
                dest.append(f[key])
    return [np.concatenate(v) for v in data]


def pretrain(dev):
    h,x,n,t,_=a.data(e.camp.fit.TRAIN,dev)
    for method in (1,10):
        for s in SEEDS:
            path=ckpt(method,s,0)
            if path.exists():continue
            torch.manual_seed(s)
            pi=policy(method).to(dev)
            if method==1:pi.load_state_dict(load(a.MODELS/f'teacher_{s}.pt'))
            opt=torch.optim.AdamW(pi.parameters(),lr=.0001 if method==1 else .0003)
            rng=torch.Generator().manual_seed(s)
            for _ in range(1800):
                r=torch.randint(len(h),(64,),generator=rng).to(dev)
                step(pi,opt,F.cross_entropy(a.logits(pi,h,x,n,r),t[r]))
            e.chunks.atomic(dict(actor=pi.state_dict()),path)


def methods(k):
    return [i for i in MODES if (7 if i in (7,8) else 1)<=k<=final_k(i) and i not in (2,3)]


def updates(k,dev):
    if k==0:return pretrain(dev)
    for i in methods(k):
        for s in SEEDS:
            if not ckpt(i,s,k).exists():fit(i,s,k,samples(i,s,k),dev)


def batch(pool,fn,jobs,name):
    print(name,len(jobs),flush=True)
    futures={pool.submit(fn,t):t for t in jobs}
    for n,f in enumerate(as_completed(futures),1):
        try:f.result()
        except Exception:
            print('failed',futures[f],flush=True)
            for other in futures:other.cancel()
            raise
        if n==len(jobs) or n%30==0:
            e.save(ROOT/'status'/(name+'.json'),dict(done=n,total=len(jobs)))


def update_process(k):
    subprocess.run([sys.executable,'-u',__file__,'update',str(k)],check=True)


def start():
    from e80_report import load as records,stats
    (ROOT/'checkpoints').mkdir(parents=True,exist_ok=True)
    for s in SEEDS:
        for i in (2,3):assert ckpt(i,s,6).exists()
    update_process(0)
    cs=m.cases('test')
    p0,p2=[records(m.OUT/'results'/f'set8_p{n}',cs) for n in (0,2)]
    with ProcessPoolExecutor(len(os.sched_getaffinity(0))) as pool:
        for k in range(1,25):
            pending=[(i,s) for i in methods(k) for s in SEEDS if not ckpt(i,s,k).exists()]
            if pending:
                batch(pool,rollout,[(i,s,k,c) for c in old.starts(k) for i,s in pending
                                    if not archive(i,s,k,c).exists()],f'round{k}')
                update_process(k)
            if k in (6,24):
                arms=range(1,7) if k==6 else range(7,13)
                batch(pool,evaluate,[(i,s,c) for c in cs for i in arms for s in SEEDS
                                     if not (eval_folder(i,s)/(c['case']+'.json')).exists()],f'test{k}')
                e.save(ROOT/f'report{k}.json',{f'E{i}_{s}':stats(records(eval_folder(i,s),cs),p2,p0)
                                             for i in arms for s in SEEDS})
    e.save(ROOT/'complete.json',dict(arms=12,seeds=list(SEEDS)))


def gate():
    from e80_report import summarize
    needed=[OUT/'sim_complete.json']+[OUT/k/'ready.json' for k in 'BCD']
    print('waiting for ABCD',flush=True)
    while not all(p.is_file() for p in needed):time.sleep(60)
    with (OUT/'cpu.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        summarize()
        print('ABCD audited',flush=True)
        start()


if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1]=='gate':
        with (OUT/'stage_E.lock').open('a') as fd:
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            gate()
    elif sys.argv[1]=='update':
        assert (OUT/'ABCD.json').is_file()
        k=int(sys.argv[2])
        try:updates(k,device())
        except torch.cuda.OutOfMemoryError:updates(k,'cpu')
