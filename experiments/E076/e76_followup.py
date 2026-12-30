"""Dependent E76 training and closed-loop evaluation; all GPU fits on physical GPU 3."""
import fcntl
import os
import sys
import time
import subprocess
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

import e76_networks as e

OUT=e.OUT
read,save=e.read,e.save
SEED=e.SEEDS[0]
SPEED_ARMS=('speed_direct','speed_fixed4','speed_random','speed_learned')


def atomic(net,key):
    e.chunks.atomic(net.state_dict(),OUT/'models'/(key+'.pt'))


def family(table):
    scores={}
    for tag,r in table.items():
        name=tag.rsplit('_',1)[0] if not tag.endswith('_joint') else tag.rsplit('_',2)[0]+'_joint'
        scores.setdefault(name,[]).append(r)
    return min(scores,key=lambda k:(-np.mean([v['double'] for v in scores[k]]),
                                    np.mean([v['capped'] for v in scores[k]]),k))


class FastPolicy(e.reachable.Student):
    def __init__(self):
        super().__init__(True)
        self.fast=e.Proposal()
        self.fast.load_state_dict(torch.load(OUT/'models/fast.pt',weights_only=True,map_location='cpu'))
        self.model=self
    def __call__(self,x):
        u=self.fast(x)
        return u[:,:,:2]*2.5,1.07+.93*u[:,:,2],u[:,:,3],torch.zeros_like(u[:,:,2])


class BudgetDriver(e.Driver):
    def __init__(self,c,arm,at=None):
        self.budget_policy=arm
        self.at=at
        self.decision_budgets={}
        tag=read(OUT/'actor_selected.json')['tag']
        super().__init__(c,8,tag)
        if arm=='speed_random':
            self.high_fraction=read(OUT/'gate.json')['validation_high_fraction']
        if arm=='speed_learned':
            self.gate=gate_model()
            self.gate.load_state_dict(torch.load(OUT/'models/gate.pt',weights_only=True,map_location='cpu'))
    def select(self,obs,pools):
        h=self.memory[obs.agent_id].sequence(obs.cycle)
        budget=8
        if self.budget_policy=='speed_fixed4' or self.at==(obs.cycle,obs.agent_id):
            budget=4
        elif self.budget_policy=='speed_learned':
            with torch.inference_mode():
                budget=8 if float(self.gate(torch.tensor(h.flatten())))>0 else 4
        elif self.budget_policy=='speed_random':
            budget=8 if self.rng.random()<self.high_fraction else 4
        self.budget=budget
        try:
            return super().select(obs,pools)
        finally:
            self.decision_budgets[self.ctrls[obs.agent_id]]=budget
            self.budget=8


def gate_model():
    return nn.Sequential(nn.Linear(4*e.base.STATE_DIM,96),nn.LayerNorm(96),nn.SiLU(),nn.Linear(96,1))


def extra_samples(c):
    dest=OUT/'gate_samples'/(c['case']+'.npz')
    if dest.exists():return
    p=BudgetDriver(c,'speed_fixed8')
    tr=e.simulate(c,p)
    y=e.base.geometry.outcome(tr)
    rng=np.random.default_rng(c['seed']+762)
    candidates=[(t,i) for t,rr in enumerate(p.records) for i,r in enumerate(rr) if len(r[1])>=2]
    h=[];gain=[]
    for idx in rng.choice(len(candidates),min(4,len(candidates)),replace=False):
        t,i=candidates[idx]
        q=BudgetDriver(c,'intervene',at=(t,i))
        branch=e.simulate(c,q)
        np.testing.assert_allclose(q.records[t][i][0],p.records[t][i][0],atol=1e-5)
        h.append(p.records[t][i][0])
        gain.append(float(y['captures']==2)-float(e.base.geometry.outcome(branch)['captures']==2))
    e.base.dump_rows(dest,h=np.asarray(h,np.float32).reshape(-1,4,e.base.STATE_DIM),gain=np.asarray(gain,np.float32))


def fit_fast():
    h,x,t,n,_,_=e.actor_data(e.camp.fit.TRAIN)
    selected=x[torch.arange(len(x),device='cuda'),t]
    y=torch.cat((selected[:,:2]/2.5,(selected[:,38:39]-1.07)/.93,2*selected[:,43:44]-1),-1).clamp(-1,1)
    torch.manual_seed(SEED)
    m=e.Proposal().cuda();opt=torch.optim.AdamW(m.parameters(),lr=.0003)
    for _ in range(1800):
        ix=torch.randint(len(h),(128,),device='cuda')
        err=(m(h[ix])-y[ix,None]).abs().mean(-1)
        loss=err.min(-1).values.mean()+.2*err[:,0].mean()
        opt.zero_grad();loss.backward();opt.step()
    atomic(m,'fast')


def fit_gate():
    def arrays(cs):
        xs=[];ys=[]
        for c in cs:
            with np.load(OUT/'gate_samples'/(c['case']+'.npz')) as f:
                xs.extend(f['h']);ys.extend(f['gain'])
        return torch.tensor(np.asarray(xs),device='cuda').flatten(1),torch.tensor(ys,device='cuda')
    h,y=arrays(e.camp.fit.TRAIN);vh,vy=arrays(e.base.VALID)
    torch.manual_seed(SEED);net=gate_model().cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0003)
    best=float('inf')
    for k in range(900):
        ix=torch.randint(len(h),(64,),device='cuda')
        loss=F.mse_loss(net(h[ix]).flatten(),y[ix]);opt.zero_grad();loss.backward();opt.step()
        if k%25==0:
            with torch.no_grad():
                z=net(vh).flatten();err=float(F.mse_loss(z,vy))
                if err<best:
                    best=err;atomic(net,'gate')
                    save(OUT/'gate.json',dict(validation_mse=err,validation_high_fraction=float((z>0).float().mean()),n=len(h)))


class Rollout(e.Driver):
    def __init__(self,c,tag):
        super().__init__(c,8,tag,sample=True)
        self.teacher=e.Driver(c,24)
        self.targets=[]
    def __call__(self,obs,ctrls,world):
        # The teacher uses separate controllers so it cannot mutate the actor's runtime.
        import copy
        if not hasattr(self,'teacher_ctrl'):
            self.teacher_ctrl=copy.deepcopy(ctrls)
        self.teacher.driver.current_captured=self.driver.current_captured
        taught,_=self.teacher(obs,self.teacher_ctrl,world)
        plans,stats=super().__call__(obs,ctrls,world)
        for i,r in enumerate(self.records[-1]):
            x=r[1]
            # Distil the nearest currently executable candidate to the high-budget teacher.
            self.targets.append(int(np.argmin(np.linalg.norm(x[:,:2]-taught[i].action,axis=1))) if len(x) else -1)
        return plans,stats


def rollout(task):
    c,tag,round_id=task
    path=OUT/'rollouts'/str(round_id)/(c['case']+'.npz')
    if path.exists():return
    torch.manual_seed(c['seed']+round_id*113)
    p=Rollout(c,tag);tr=e.simulate(c,p)
    returns=np.zeros(len(p.records),np.float32)
    if len(tr['captures'])==2:
        returns[:]=.99**np.arange(len(returns)-1,-1,-1)
    e.archive(path,[r for cycle in p.records for r in cycle],ret=np.repeat(returns,2),target=p.targets)


def update_rl(k):
    original=read(OUT/'actor_selected.json')['tag']
    prefix=original if k==1 else original+'_ppo'+str(k-1)
    torch.manual_seed(SEED+k)
    actor=e.load(prefix).cuda().train()
    il=e.load(original if k==1 else original+'_il'+str(k-1)).cuda().train()
    critic=nn.Sequential(nn.Linear(2*e.base.STATE_DIM,128),nn.SiLU(),nn.Linear(128,1)).cuda()
    if k>1:critic.load_state_dict(torch.load(OUT/'models'/f'central{k-1}.pt',weights_only=True))
    opts=[torch.optim.AdamW(list(actor.parameters())+list(critic.parameters()),lr=.0001),
          torch.optim.AdamW(il.parameters(),lr=.0001)]
    buckets=[[] for _ in range(8)];joint=[]
    for path in sorted((OUT/'rollouts'/str(k)).glob('*.npz')):
        with np.load(path) as f:
            joint.append(np.repeat(f['h'][:,-1].reshape(-1,2*e.base.STATE_DIM),2,axis=0))
            for z,key in zip(buckets,('h','x','n','j','lp','ret','target','teacher')):z.append(f[key])
    h,x,n,j,lp,ret,target,teacher,state=[torch.from_numpy(np.concatenate(z)).cuda() for z in buckets+[joint]]
    valid=torch.where((n>1)&(j>=0)&(target>=0))[0]
    torch.manual_seed(SEED+k)
    with torch.no_grad():adv=ret-critic(state).flatten();adv=(adv-adv[valid].mean())/adv[valid].std().clamp_min(.01)
    for _ in range(4):
        for ix in valid[torch.randperm(len(valid),device='cuda')].split(128):
            mask=torch.arange(e.PAD,device='cuda')[None]<n[ix,None]
            dist=torch.distributions.Categorical(logits=actor(h[ix],x[ix],mask))
            ratio=(dist.log_prob(j[ix])-lp[ix]).exp()
            policy=-torch.minimum(ratio*adv[ix],ratio.clamp(.8,1.2)*adv[ix]).mean()
            loss=policy+.5*F.mse_loss(critic(state[ix]).flatten(),ret[ix])-.01*dist.entropy().mean()
            opts[0].zero_grad();loss.backward();nn.utils.clip_grad_norm_(actor.parameters(),.5);opts[0].step()
            loss=F.cross_entropy(il(h[ix],x[ix],mask),target[ix])
            opts[1].zero_grad();loss.backward();opts[1].step()
    atomic(actor,original+'_ppo'+str(k));atomic(critic,'central'+str(k));atomic(il,original+'_il'+str(k))


def gpu(*args):
    subprocess.run([sys.executable,__file__,*map(str,args)],check=True)


def wave(split,arms,workers=92):
    cs=read(OUT/split/'cases.json')
    jobs=[(split,arms[(i+j)%len(arms)],c) for i,c in enumerate(cs) for j in range(len(arms))]
    jobs=[job for job in jobs if not (OUT/split/'results'/job[1]/(job[2]['case']+'.json')).exists()]
    if jobs:e.run_pool(e.evaluation,jobs,workers,split+'_'+arms[0])


@contextmanager
def speed_lane_lock():
    with (OUT/'speed_development.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        yield


def speed_during_training():
    cases=read(OUT/'development'/'cases.json')
    workers=min(48,len(os.sched_getaffinity(0)))
    with speed_lane_lock(), ProcessPoolExecutor(workers) as pool:
        jobs=((arm,c) for c in cases for arm in SPEED_ARMS
              if not (OUT/'development'/'results'/arm/(c['case']+'.json')).exists())
        pending=set()
        while True:
            while len(pending)<workers and not (OUT/'models'/'central6.pt').exists():
                job=next(jobs,None)
                if job is None:
                    break
                arm,case=job
                pending.add(pool.submit(e.evaluation,('development',arm,case)))
            if not pending:
                break
            done,pending=wait(pending,return_when=FIRST_COMPLETED)
            for future in done:
                future.result()


def states():
    cs=e.camp.fit.TRAIN+e.base.VALID
    while not all((OUT/'joint'/(c['case']+'.json')).exists() for c in cs):
        time.sleep(15)
    save(OUT/'joint_done.json',True)
    # Reuse the label lane immediately, while the 20-core controls and GPU jobs finish.
    independent=e.GEN+e.VALUES
    for tag in independent:e.wait_for(OUT/'fits'/(tag+'.json'))
    wave('development',independent,72)
    e.wait_for(OUT/'controls_done.json');e.wait_for(OUT/'gpu_done.json')
    gpu('jointfit')
    enriched=[t+'_joint' for t in e.VALUES]
    wave('development',e.TAGS+enriched)
    tab={tag:e.metrics('development',tag) for tag in e.TAGS+independent+enriched}
    families=[family({t:tab[t] for t in group}) for group in (e.TAGS,e.VALUES+enriched,e.GEN)]
    tag=families[0]+'_'+str(SEED)
    save(OUT/'actor_selected.json',dict(tag=tag,families=families,development=tab))
    gpu('fast')
    e.run_pool(extra_samples,cs,92,'gate_labels')
    gpu('gate')
    online_and_blind()


def online_and_blind():
    selected_family=read(OUT/'actor_selected.json')
    tag=selected_family['tag']
    families=selected_family['families']
    rounds=6
    for k in range(1,rounds+1):
        if all((OUT/'models'/name).exists() for name in (tag+f'_ppo{k}.pt',tag+f'_il{k}.pt',f'central{k}.pt')):
            continue
        prev=tag if k==1 else tag+'_ppo'+str(k-1)
        rng=np.random.default_rng(76080+k)
        selected=[e.camp.fit.TRAIN[i] for i in rng.choice(len(e.camp.fit.TRAIN),48,replace=False)]
        e.run_pool(rollout,[(c,prev,k) for c in selected],92,'online_'+str(k))
        gpu('ppo',k)
    extra=[tag+'_ppo6',tag+'_il6',*SPEED_ARMS]
    with speed_lane_lock():
        wave('development',extra)
    locked=['set8','random12']+[(f[:-6]+'_'+str(s)+'_joint' if f.endswith('_joint') else f+'_'+str(s)) for f in families for s in e.SEEDS]+extra
    save(OUT/'locked.json',dict(arms=locked,development={t:e.metrics('development',t) for t in extra}))
    wave('blind',locked)
    report={tag:e.metrics('blind',tag) for tag in locked}
    for key in report:
        root=OUT/'blind'/'results'/key
        rows=[read(f) for f in root.glob('*.json')]
        report[key]['team_cycle_p95_ms']=float(np.percentile(np.concatenate([r['team_latency'] for r in rows]),95))
    save(OUT/'report.json',report)


if __name__=='__main__':
    torch.set_num_threads(1)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='3':raise RuntimeError('E76 requires physical GPU 3')
    cmd=sys.argv[1]
    if cmd=='run':states()
    elif cmd=='resume_online':online_and_blind()
    elif cmd=='jointfit':e.gpu_queue([t+'_joint' for t in e.VALUES],3)
    elif cmd=='fast':fit_fast()
    elif cmd=='gate':fit_gate()
    elif cmd=='speed_during_training':speed_during_training()
    elif cmd=='ppo':
        k=int(sys.argv[2])
        update_rl(k)
        if k==6:
            # A running coordinator may predate the development-wave lock.
            # Drain any speed evaluations before that coordinator lists missing cases.
            with speed_lane_lock():
                pass
