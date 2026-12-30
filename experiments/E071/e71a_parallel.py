"""E71_a: chunk policies, independent scaling axes, and centralized-critic PPO."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

import os
import time
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "experiments/E071"))

import e71_ranking as old
from e59_search import read,save,paired

base=old.base
from experiment_paths import output as experiment_output

OUT = experiment_output("E071/A")
CASES=read(old.OUT/'holdout.json')
SEEDS=(71,72,73)
BATCH=128
STEPS=8
ANCHOR='small_80_600_71'


def atomic(model,path):
    tmp=path.with_suffix('.tmp')
    torch.save(model,tmp)
    tmp.replace(path)


def dataset(cases):
    xs,ys,masks=[],[],[]
    for c in cases:
        with np.load(base.OUT/'current'/(c['case']+'.npz')) as f:
            x,y=f['action_x'],f['action_y']
        ids=x[:,-1,277].astype(int)
        times=np.rint(x[:,-1,275]*80).astype(int)
        for agent in (0,1):
            take=np.where(ids==agent)[0]
            assert np.all(np.diff(times[take])==1)
            labels=y[take].copy()
            labels[:,:2]/=2.5
            labels[:,2]=(labels[:,2]-1.07)/.93
            labels[:,3]=2*labels[:,3]-1
            ys.append(np.concatenate([labels,labels[np.minimum(np.arange(len(take))+1,len(take)-1)]],axis=1))
            mask=np.ones((len(take),8),np.float32)
            mask[-1,4:]=0
            masks.append(mask)
            xs.append(x[take])
    return [torch.from_numpy(np.concatenate(items)).float() for items in (xs,ys,masks)]


class Chunk(nn.Module):
    def __init__(self,kind):
        super().__init__()
        width=128 if kind=='large' else 64
        self.kind=kind
        self.input=nn.Linear(base.STATE_DIM,width)
        self.pos=nn.Parameter(torch.zeros(4,width))
        layer=nn.TransformerEncoderLayer(width,4,4*width,dropout=0.,batch_first=True)
        self.history=nn.TransformerEncoder(layer,4 if kind=='large' else 2)
        self.head=nn.Sequential(nn.Linear(width+(9 if kind=='diff' else 0),width),nn.SiLU(),nn.Linear(width,8))
        self.register_buffer('alpha',torch.cos(torch.linspace(0,1,STEPS+1)*1.55).square())

    def encode(self,x):
        return self.history(self.input(x)+self.pos)[:,-1]

    def noise(self,h,y,t):
        return self.head(torch.cat([h,y,t[:,None]/STEPS],dim=-1))

    def forward(self,x):
        h=self.encode(x)
        if self.kind!='diff':
            return self.head(h).tanh()
        y=torch.randn(len(x),8,device=x.device)
        for k in range(STEPS,0,-1):
            eps=self.noise(h,y,torch.full((len(x),),k,device=x.device))
            clean=((y-(1-self.alpha[k]).sqrt()*eps)/self.alpha[k].sqrt()).clamp(-1,1)
            y=self.alpha[k-1].sqrt()*clean+(1-self.alpha[k-1]).sqrt()*eps
        return y


def objective(model,x,y,m):
    if model.kind=='diff':
        t=torch.randint(1,STEPS+1,(len(x),),device=x.device)
        a=model.alpha[t,None]
        noise=torch.randn_like(y)
        pred=model.noise(model.encode(x),a.sqrt()*y+(1-a).sqrt()*noise,t)
        error=(pred-noise).square()
    else:
        error=F.smooth_l1_loss(model(x),y,reduction='none')
    return (m*error).sum()/m.sum()


def fit(tag):
    kind,n,updates,seed=tag.split('_')
    path=OUT/(tag+'.pt')
    if path.exists():return
    torch.manual_seed(int(seed))
    model=Chunk(kind).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4)
    data=dataset(base.TRAIN[:int(n)])
    if kind=='dagger':
        data2=[[],[],[]]
        for p in sorted((OUT/'corrections').glob('*.npz')):
            with np.load(p) as f:
                for bucket,key in zip(data2,('x','y','mask')):bucket.append(torch.tensor(f[key]))
        data=[torch.cat([v,*extra]) for v,extra in zip(data,data2)]
    x,y,m=[v.cuda() for v in data]
    vx,vy,vm=[v.cuda() for v in dataset(base.VALID)]
    for step in range(1,int(updates)+1):
        ix=torch.randint(len(x),(BATCH,),device=x.device)
        loss=objective(model,x[ix],y[ix],m[ix])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if step%100==0:
            save(OUT/'training'/(tag+'.json'),dict(update=step,loss=float(loss.detach()),examples=len(x)))
    model.eval()
    with torch.no_grad():
        err=sum(float(((model(v)-t).abs()*w).sum()) for v,t,w in zip(vx.split(256),vy.split(256),vm.split(256)))/float(vm.sum())
    save(OUT/'validation'/(tag+'.json'),dict(masked_action_mae=err,updates=int(updates),examples=len(x)))
    atomic(model.state_dict(),path)


def actor(tag):
    kind=tag.split('_')[0]
    model=Chunk('small' if kind=='ppo' else kind)
    model.load_state_dict(torch.load(OUT/(tag+'.pt'),map_location='cpu',weights_only=True))
    return model.eval()


class Policy:
    def __init__(self,tag,stochastic=False):
        self.model=actor(tag)
        self.memory=[base.Memory(),base.Memory()]
        self.rows=[]
        self.stochastic=stochastic

    @torch.inference_mode()
    def act(self,obs,scan,captured):
        mem=self.memory[obs.agent_id]
        mem.add(base.local_input(obs,scan,captured),obs.cycle,obs.belief.captured)
        x=mem.sequence(obs.cycle)
        mean=self.model(torch.tensor(x)[None])[0,:4]
        action=mean
        if self.stochastic:
            dist=torch.distributions.Normal(mean,.16)
            action=dist.sample()
            self.rows.append((x.copy(),action.numpy(),float(dist.log_prob(action).sum()),obs.cycle,obs.agent_id))
        u=action.clamp(-1,1).numpy()
        delta=u[:2]*2.5
        return base.LocalPlan(obs.agent_id,obs.pose+delta,delta,0.,0,-1,True,float(1.07+.93*u[2]),bool(u[3]>=0))


def corrections(case):
    from types import SimpleNamespace
    path=OUT/'corrections'/(case['case']+'.npz')
    if path.exists():return
    policy=Policy(ANCHOR)
    chooser=base.geometry.root_planner('geom_reward')
    driver=SimpleNamespace(record_capture_count=True)
    boxes=read(Path(case['path']))['map']
    xs,ys=[],[]
    def plan(obs,ctrls,world):
        labels,stats=chooser(obs,ctrls,world)
        plans={}
        for i,o in obs.items():
            scan=base.raycast_scan(o.pose,boxes,stamp=float(o.cycle),num_rays=256,max_range=10.)
            plans[i]=policy.act(o,scan,driver.current_captured)
            if o.cycle%3==0:
                p=labels[i]
                xs.append(policy.memory[i].sequence(o.cycle))
                ys.append([*(p.action/2.5),(p.duration-1.07)/.93,2*int(p.pass_through)-1,0,0,0,0])
        return plans,stats
    cfg=base.settings()
    cfg.update(team_planner=plan,search_experiment=driver)
    base.play(case,**cfg)
    base.dump_rows(path,x=np.asarray(xs),y=np.asarray(ys,np.float32),mask=np.tile(np.array([1]*4+[0]*4,np.float32),(len(xs),1)))


def evaluate(task):
    tag,c,*folder=task
    dest=OUT/(folder[0] if folder else 'eval')/tag/(c['case']+'.json')
    if dest.exists():return
    torch.manual_seed(c['seed'])
    if tag=='planner':
        planner=base.ForecastPlanner('forecast',read(Path(c['path']))['map'])
        cfg=base.settings()
        cfg.update(team_planner=planner,search_experiment=planner.driver)
        trace=base.play(c,**cfg)
    else:
        policy=old.previous.GoalStudent(True) if tag=='goal' else Policy(tag)
        trace=old.play(c,policy)
    latency=[]
    bad=0
    for step in trace['logs']:
        for aid,r in step['minco'].items():
            sensor=step['sensor_stats'][aid]
            planning=step['coordination']['agent_planning_ms'][aid] if tag=='planner' else 0.
            latency.append(sensor['local_decision_ms']+planning+sensor['message_ms']+r['executor_ms'])
            bad+=not r['feasible']
    save(dest,dict(case=c['case'],seed=c['seed'],opponent=OUT.name,**base.geometry.outcome(trace),
        latency=latency,decisions=len(latency),bad=int(bad)))


def rollout(task):
    tag,c,seed=task
    torch.manual_seed(seed)
    policy=Policy(tag,True)
    trace=old.play(c,policy)
    logs=trace['logs']
    assert len(policy.rows)==2*len(logs)
    rewards=np.zeros(len(logs),np.float32)
    for cap in trace['captures']:
        k=min(len(logs)-1,max(0,int(np.ceil(cap['time']))-1))
        rewards[k]+=1
    if len(trace['captures'])==2:rewards[-1]+=2
    returns=np.zeros_like(rewards)
    running=0.
    for k in reversed(range(len(logs))):
        running=rewards[k]+.99*running
        returns[k]=running
    x,u,lp,t,i=zip(*policy.rows)
    assert np.array_equal(np.array(i).reshape(-1,2),np.tile([0,1],(len(logs),1)))
    return np.array(x),np.array(u),np.array(lp,np.float32),np.repeat(returns,2)


def rl_update(k):
    torch.manual_seed(7100+k)
    model=actor(ANCHOR if k==1 else f'ppo_{k-1}').cuda()
    anchor=actor(ANCHOR).cuda()
    critic=nn.Sequential(nn.Linear(2*base.STATE_DIM,96),nn.SiLU(),nn.Linear(96,1)).cuda()
    opt=torch.optim.AdamW([*model.parameters(),*critic.parameters()],lr=.0001)
    if k>1:
        ck=torch.load(OUT/'critic.pt',weights_only=True)
        critic.load_state_dict(ck['critic'])
        opt.load_state_dict(ck['opt'])
    with np.load(OUT/'rollouts.npz') as f:
        x,u,lp,ret=[torch.tensor(f[key],device='cuda') for key in ('x','u','lp','ret')]
    joint=x[:,-1].reshape(-1,2*base.STATE_DIM).repeat_interleave(2,dim=0)
    with torch.no_grad():
        adv=ret-critic(joint).flatten()
        adv=(adv-adv.mean())/adv.std().clamp_min(.001)
        reference=torch.cat([anchor(q)[:,:4] for q in x.split(256)])
    for _ in range(3):
        for ix in torch.randperm(len(x)).split(128):
            mean=model(x[ix])[:,:4]
            dist=torch.distributions.Normal(mean,.16)
            ratio=(dist.log_prob(u[ix]).sum(-1)-lp[ix]).exp()
            policy=-torch.minimum(ratio*adv[ix],ratio.clamp(.8,1.2)*adv[ix]).mean()
            loss=policy+.5*F.mse_loss(critic(joint[ix]).flatten(),ret[ix])+.2*F.mse_loss(mean,reference[ix])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),.5)
            opt.step()
    atomic(dict(critic=critic.state_dict(),opt=opt.state_dict()),OUT/'critic.pt')
    atomic(model.state_dict(),OUT/f'ppo_{k}.pt')


def child(*args):
    subprocess.run([sys.executable,__file__,*map(str,args)],check=True)


def batch(pool,fn,tasks):
    futures=[pool.submit(fn,t) for t in tasks]
    for f in as_completed(futures):f.result()


def wait_anchor():
    while not (OUT/(ANCHOR+'.pt')).exists():
        time.sleep(5)


def lane(name):
    workers=len(os.sched_getaffinity(0))
    with ProcessPoolExecutor(workers) as pool:
        if name=='budget':
            configs=[('small',80,600),('small',40,600),('small',80,1800),('large',80,600)]
            tags=[f'{k}_{n}_{s}_{seed}' for seed in SEEDS for k,n,s in configs]
            for tag in tags:
                child('fit',tag)
                batch(pool,evaluate,[(tag,c) for c in CASES])
        elif name=='sequence':
            tags=[f'diff_80_600_{s}' for s in SEEDS]
            for tag in tags:
                child('fit',tag)
                batch(pool,evaluate,[(tag,c) for c in CASES])
            wait_anchor()
            batch(pool,corrections,base.TRAIN[:32])
            tag='dagger_80_600_71'
            child('fit',tag)
            batch(pool,evaluate,[(tag,c) for c in CASES])
        else:
            batch(pool,evaluate,[('goal',c) for c in CASES])
            wait_anchor()
            for k in range(1,17):
                if (OUT/f'ppo_{k}.pt').exists():continue
                tag=ANCHOR if k==1 else f'ppo_{k-1}'
                ids=np.random.default_rng(7100+k).choice(len(base.TRAIN),16,replace=False)
                data=list(pool.map(rollout,[(tag,base.TRAIN[i],710000+k*16+j) for j,i in enumerate(ids)]))
                np.savez(OUT/'rollouts.npz',**{key:np.concatenate(v) for key,v in zip(('x','u','lp','ret'),zip(*data))})
                child('rl_update',k)
                save(OUT/'rl_progress.json',dict(updates=k,episodes=16*k))
            batch(pool,evaluate,[('ppo_16',c) for c in CASES])
    save(OUT/(name+'_done.json'),True)
    if all((OUT/(n+'_done.json')).exists() for n in ('budget','sequence','ctde')):
        rows={p.name:[read(p/(c['case']+'.json')) for c in CASES] for p in (OUT/'eval').iterdir()}
        results={}
        for tag,rs in rows.items():
            results[tag]=dict(double=sum(r['captures']==2 for r in rs),first=sum(r['captures']>0 for r in rs),
                collisions=sum(r['collisions'] for r in rs),infeasible=sum(r['bad'] for r in rs)/sum(r['decisions'] for r in rs),
                single_car_p95_ms=float(np.percentile(np.concatenate([r['latency'] for r in rs]),95)),
                against_bc=paired(rs,rows[ANCHOR]),against_goal=paired(rs,rows['goal']))
        save(OUT/'report.json',results)


if __name__=='__main__':
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    cmd,arg=sys.argv[1:]
    if cmd=='fit':fit(arg)
    elif cmd=='rl_update':rl_update(int(arg))
    else:lane(arg)
