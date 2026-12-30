"""PPO on continuous tactical displacements. Critic never enters the acting policy."""
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
sys.path[1:1] = [str(_REPO / folder) for folder in ("code/legacy_runs", "experiments/E083")]

from e86_data import *
from experiment_paths import output as experiment_output
from e85_eval import RoutePlanner,trained
from e83_ppo import norm,ppo
from torch.distributions import Normal
from e84_data import archive
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from collections import deque
from functools import lru_cache
import multiprocessing as mp

ARMS=('F1','F2','F3','F8')
SIGMA=.55
TARGETS=(100000,300000,1000000)

def folder(g,s):return OUT/g/str(s)
def path(g,s,k,c):return folder(g,s)/f'batch{k}'/(c['case']+'.npz')
def model(s):
    from e85_offline import Route
    net=Route('B1')
    net.load_state_dict(load(PREV/'B1'/f'{s}.pt')['net'])
    return net

@lru_cache(4)
def policy(g,s,k):
    net=model(s)
    if k:net.load_state_dict(load(folder(g,s)/f'{k}.pt')['net'])
    return net.eval()

class Explore(RoutePlanner):
    def advance(self,o):
        assert len(self.rows)==o.cycle
        h=self.memory[o.agent_id].sequence(o.cycle)
        mu=self.brain(torch.from_numpy(h)[None])[0]
        dist=Normal(mu,SIGMA)
        a=dist.sample()
        self.rows.append((h,a.numpy(),float(dist.log_prob(a).sum())))
        self.goal=np.clip(o.pose+a.numpy(),-9,9)

@torch.inference_mode()
def play(job,trial=False):
    g,s,k,c=job
    torch.manual_seed(c['seed']+k*65537+s)
    ps={i:Explore(c,'B1',policy(g,s,k-1)) for i in (0,1)}
    import network_search_positions as sim
    orig=sim.StudentEvader
    if g in ('G1','G2'):
        class Opponent(orig):
            def __init__(self,*args,**kw):
                super().__init__(*args,**kw)
                if g=='G1':
                    self.simulations=4 if k<=10 else 12 if k<=25 else 32
                else:
                    j=(c['seed']+k+s)%19
                    if j:
                        ck=experiment_output("E083")/'SP'/'ckpt'/f'{771+(j-1)//6}_{1+(j-1)%6}.pt'
                        self.net.load_state_dict(load(ck)['evader'])
        sim.StudentEvader=Opponent
    try:tr=m.run(c,0 if g=='F8' else 2,ps,5 if trial else 80)
    finally:sim.StudentEvader=orig
    T=len(tr['logs'])
    h,a,lp=[np.asarray(x,'f').reshape(T,2,*shape) for x,shape in zip(zip(*(p.rows[t] for t in range(T) for p in ps.values())),[(4,432),(2,),()])]
    assert np.all(h[:,:, -1,277]==np.arange(2)) and np.isfinite(h).all()
    mask=np.array([r[3]>=0 for r in m.records(ps)]).reshape(T,2)
    assert np.allclose(h,np.array([r[0] for r in m.records(ps)]).reshape(h.shape))
    if g=='F8':assert not h[:,:,-1,431].any()
    reward=np.array([len(row['captures'])*.1 for row in tr['logs']],'f')
    reward[-1]+=int(len(tr['captures'])==2)
    for i in range(T-2,-1,-1):reward[i]+=.99*reward[i+1]
    data=dict(h=h,a=a,lp=lp,mask=mask,ret=reward)
    if trial:return data
    archive(path(*job),**data)

def update(g,s,k,eps,trial=False):
    torch.manual_seed(s+97*k)
    actor=model(s)
    anchor=model(s).requires_grad_(False)
    central=g in ('F3','F8','G1','G2')
    critic=nn.Sequential(nn.Linear(864 if central else 432,128),nn.Tanh(),nn.Linear(128,1))
    opt=torch.optim.AdamW([dict(params=actor.parameters(),lr=1e-5),dict(params=critic.parameters(),lr=5e-4)])
    root=folder(g,s)
    total=0
    if k>1:
        w=load(root/f'{k-1}.pt')
        actor.load_state_dict(w['net']);critic.load_state_dict(w['critic']);opt.load_state_dict(w['opt']);total=w['total']
    h,a,old,mask,ret=[torch.from_numpy(np.concatenate([x[name] for x in eps])) for name in ('h','a','lp','mask','ret')]
    total+=len(h)
    v=h[:,:,-1]
    if central:v=v.flatten(1)[:,None].expand(-1,2,-1)
    v=v.flatten(0,1);h=h.flatten(0,1);a=a.flatten(0,1);old=old.flatten();mask=mask.flatten()
    ret=ret.repeat_interleave(2)
    with torch.no_grad():
        ref=anchor(h)
        err=Normal(actor(h),SIGMA).log_prob(a).sum(1)-old
        assert err.abs().max()<.001,err.abs().max()
        adv=norm(ret-critic(v).flatten())
    assert mask.any()
    for _ in range(4):
        for ix in torch.randperm(len(h)).split(256):
            j=ix[mask[ix]]
            if not len(j):continue
            mu=actor(h[j])
            lp=Normal(mu,SIGMA).log_prob(a[j]).sum(1)
            if ((lp-old[j]).exp()-1-(lp-old[j])).mean().item()>.025:break
            loss=ppo(lp,old[j],adv[j])+.5*F.mse_loss(critic(v[ix]).flatten(),ret[ix])
            if g=='F2':loss=loss+.2*(mu-ref[j]).square().sum(1).mean()/(2*SIGMA**2)
            opt.zero_grad();loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(),.5,error_if_nonfinite=True)
            nn.utils.clip_grad_norm_(critic.parameters(),1.,error_if_nonfinite=True)
            opt.step()
    print(time.ctime(),g,s,k,'steps',total,'mask',float(mask.float().mean()),'loss',float(loss.detach()))
    if not trial:
        e.chunks.atomic(dict(net=actor.state_dict(),critic=critic.state_dict(),opt=opt.state_dict(),total=total),root/f'{k}.pt')
    return total

def finish_batch(group):
    # Load in the original draw order, regardless of rollout completion order.
    eps=[]
    for j in group:
        with np.load(path(*j)) as z:eps.append(dict(z))
    g,s,k,_=group[0]
    n=update(g,s,k,eps)
    root=folder(g,s)
    for target in TARGETS:
        if n>=target and not (root/f'{target}.json').exists():
            e.save(root/f'{target}.json',dict(k=k,total=n))
    for j in group:path(*j).unlink()
    pinned={e.read(p)['k'] for p in root.glob('*.json')}
    if k>2 and k-2 not in pinned:(root/f'{k-2}.pt').unlink(missing_ok=True)
    return n

class Headroom:
    """Adjust rollout concurrency to shared host load without repinning workers."""
    def __init__(self):
        self.last=None
        self.limit=56

    def sample(self,ceiling):
        now=time.monotonic()
        if self.last is None or now-self.last[0]>=10:
            with open('/proc/stat') as f:
                ticks=list(map(int,f.readline().split()[1:9]))
            total,idle=sum(ticks),ticks[3]
            if self.last and total>self.last[1]:
                busy=1-(idle-self.last[2])/(total-self.last[1])
                delta=round((.925-busy)*(os.cpu_count() or 1))
                self.limit=max(1,min(ceiling,self.limit+max(-10,min(4,delta))))
            self.last=now,total,idle
        return min(self.limit,ceiling)

headroom=Headroom()

def capacity(arms):
    w=len(os.sched_getaffinity(0))
    results=OUT/'results'
    if not IS_TITAN and not all((results/f'{g}.done.json').is_file()
            for g in ('C8','C9','C10','C11','C12','C13','C14','C15','I1','I2','H2')):
        w-=20
    if any(all((folder(g,s)/'100000.json').is_file() for s in SEEDS)
           and not (results/f'{g}.done.json').is_file() for g in arms):
        w-=12
    if not IS_TITAN and os.getenv('E86_HEADROOM')=='1':
        w=headroom.sample(max(1,w))
    return max(1,w)

def run(pool,arms):
    verify()
    assert len(set(arms))==len(arms)
    pre={g:pool.submit(play,(g,771,1,cases('valid')[0]),True) for g in arms}
    for g,f in pre.items():update(g,771,1,[f.result()],True)
    print('preflight passed',arms)
    train=cases('train')
    batches={};queues={};left={};running={};updates=deque()
    def schedule(key,k,n):
        g,s=key
        root=folder(g,s)
        for target in TARGETS:
            if n>=target and not (root/f'{target}.json').exists():
                e.save(root/f'{target}.json',dict(k=k,total=n))
        if n>=TARGETS[-1]:return
        ii=np.random.default_rng(86000+k).choice(len(train),32,replace=False)
        group=[(g,s,k+1,train[i]) for i in ii]
        batches[key]=group
        q=deque(j for j in group if not path(*j).exists())
        left[key]=len(q)
        if q:queues[key]=q
        else:updates.append(key)
        print(time.ctime(),'batch',g,s,k+1,'remaining',len(q))
    for g in arms:
        for s in SEEDS:
            root=folder(g,s);root.mkdir(exist_ok=True,parents=True)
            k=max([int(p.stem) for p in root.glob('*.pt') if p.stem.isdigit()] or [0])
            schedule((g,s),k,load(root/f'{k}.pt')['total'] if k else 0)
    # Each policy owns one outstanding batch. Keep optimizer memory in a small pool.
    last=0;completed=0
    # Preflight has already initialized autograd in this process.
    with ProcessPoolExecutor(3,mp_context=mp.get_context('spawn')) as trainers:
        while batches:
            limit=capacity(arms)
            while len(running)<limit and (updates or queues):
                if updates:
                    key=updates.popleft()
                    running[trainers.submit(finish_batch,batches[key])]=(key,True)
                else:
                    key=next(iter(queues))
                    q=queues.pop(key)
                    running[pool.submit(play,q.popleft())]=(key,False)
                    if q:queues[key]=q
            if time.time()-last>=60:
                last=time.time()
                print(time.ctime(),'workers',len(running),'limit',limit,'rollouts',completed)
            assert running
            for f in wait(running,return_when=FIRST_COMPLETED).done:
                key,is_update=running.pop(f)
                result=f.result()
                if is_update:
                    schedule(key,batches.pop(key)[0][2],result)
                else:
                    completed+=1
                    left[key]-=1
                    if not left[key]:updates.append(key)

if __name__=='__main__':
    with ProcessPoolExecutor(len(os.sched_getaffinity(0))) as pool:run(pool,sys.argv[1:] or ARMS)
