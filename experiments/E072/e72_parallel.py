"""E72. Planner timing, reachable transformer proposals, and post-capture handoff."""
import os
import sys
import time
import subprocess
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

_REPO = Path(__file__).resolve().parents[2]
sys.path[1:1] = [str(_REPO / folder) for folder in ("code/legacy_runs", "experiments/E062")]

import e71a_parallel as exp
import e69_reacquisition as motion
from e59_search import geometric_order, paired, read, save
from network_search_positions import Setup
from e62_followup import _legal

base=exp.base
from experiment_paths import output as experiment_output

OUT = experiment_output("E072")
PLANNERS=('full','first8','rank8','first12','rank12')
STUDENTS=('motion_net','motion_goal')
DIAG=('student','teacher_after','project_after')


def manifest():
    rng=np.random.default_rng(72001)
    cases=[]
    for i,source in enumerate(exp.CASES):
        world=read(Path(source['path']))
        points=[]
        while len(points)<4:
            p=rng.uniform(-8.7,8.7,2)
            if _legal(p,np.asarray(world['map'])) and all(np.linalg.norm(p-q)>=(3 if j<2<=len(points) else 2) for j,q in enumerate(points)):
                points.append(p)
        world['worlds'][0]['initial'][:8]=np.ravel(points).tolist()
        name=f'e72_{i:03}'
        path=OUT/'worlds'/(name+'.json')
        save(path,world)
        cases.append(dict(case=name,path=str(path),seed=int(rng.integers(2**30))))
    save(OUT/'cases.json',cases)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone=exp.actor('small_80_1800_71')
        self.backbone.head=nn.Identity()
        self.head=nn.Linear(64,20)

    def forward(self,x):
        out=self.head(self.backbone.encode(x)).reshape(-1,4,5)
        duration=.14+1.86*out[...,2].sigmoid()
        t=duration[...,None]
        residual=out[...,:2].tanh()
        residual=residual/residual.norm(dim=-1,keepdim=True).clamp_min(1.)
        v=x[:,-1,278:280][:,None]
        a=x[:,-1,280:282][:,None]
        d=v*t+.15*a*t.square()+.45*motion.ACC*t.square()*residual
        d=d/(d.norm(dim=-1,keepdim=True)/(motion.SPEED*t)).clamp_min(1.)
        return d,duration,out[...,3],out[...,4]


def fit():
    torch.manual_seed(72)
    model=Decoder().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.0003)
    x,y,_=exp.dataset(base.TRAIN)
    xx=[x]; yy=[y]
    for p in sorted((exp.OUT/'corrections').glob('*.npz')):
        with np.load(p) as f:
            xx.append(torch.tensor(f['x']))
            yy.append(torch.tensor(f['y']))
    x,y=torch.cat(xx).cuda(),torch.cat(yy).cuda()
    vx,vy,_=exp.dataset(base.VALID)
    def loss(x,y):
        d,t,p,logits=model(x)
        err=(d-y[:,None,:2]*2.5).abs().mean(-1)+(t-(1.07+.93*y[:,2:3])).abs()
        err+=.25*F.binary_cross_entropy_with_logits(p,((1+y[:,3:4])/2).expand_as(p),reduction='none')
        best,index=err.min(1)
        return best.mean()+.3*F.cross_entropy(logits,index)
    best=float('inf')
    for k in range(1800):
        ix=torch.randint(len(x),(128,),device='cuda')
        opt.zero_grad()
        loss(x[ix],y[ix]).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if (k+1)%100==0:
            with torch.no_grad():
                val=sum(float(loss(a.cuda(),b.cuda()))*len(a) for a,b in zip(vx.split(256),vy.split(256)))/len(vx)
            if val<best:
                best=val
                exp.atomic(model.state_dict(),OUT/'motion.pt')
            save(OUT/'training.json',dict(update=k+1,validation=val,best=best,rows=len(x)))


class Student(exp.old.previous.GoalStudent):
    def __init__(self,arm):
        super().__init__(True)
        self.arm=arm
        self.teacher_endpoint=None
        if arm in STUDENTS:
            self.model=Decoder()
            self.model.load_state_dict(torch.load(OUT/'motion.pt',map_location='cpu',weights_only=True))
            self.model.eval()

    def candidate_order(self,obs,delta,duration,logits):
        if self.teacher_endpoint is not None:
            return np.argsort(np.linalg.norm(obs.pose+delta-self.teacher_endpoint,axis=1),kind='stable')
        if self.arm=='motion_net':
            return np.argsort(-logits,kind='stable')
        return super().candidate_order(obs,delta,duration,logits)


class Planner(base.ForecastPlanner):
    def __init__(self,arm,boxes):
        super().__init__('forecast',boxes)
        self.arm=arm
        self.rank=Setup('rank3') if arm.startswith('rank') else None
        self.profile=Counter()
        self.bound=set()

    def __call__(self,observations,controllers,world):
        for i,ctrl in controllers.items():
            if i in self.bound:continue
            self.bound.add(i)
            if self.arm!='full':
                ctrl.high_simulations=int(''.join(filter(str.isdigit,self.arm)))
                ctrl.candidate_shortlist=self.rank.shortlist if self.rank else Setup('first3').shortlist
            original=ctrl._expand
            def timed(node,deadline,original=original,controller=ctrl):
                start=time.perf_counter()
                original(node,deadline)
                self.profile['expand_ms']+=1000*(time.perf_counter()-start)
                self.profile['tested']+=controller.evaluations
                self.profile['feasible_children']+=len(node.children)
            ctrl._expand=timed
        start=time.perf_counter()
        result=super().__call__(observations,controllers,world)
        self.profile['planner_ms']+=1000*(time.perf_counter()-start)
        return result

    def forecast(self,*args):
        start=time.perf_counter()
        result=super().forecast(*args)
        self.profile['forecast_ms']+=1000*(time.perf_counter()-start)
        return result


class Handoff:
    def __init__(self,arm,boxes):
        self.arm=arm
        self.boxes=boxes
        self.teacher=Planner('full',boxes)
        self.driver=self.teacher.driver
        self.policy=Student('student')
        self.start=None

    def __call__(self,observations,controllers,world):
        # Shadow teacher from cycle zero so its 12-second memory matches the intervention state.
        plans,stats=self.teacher(observations,controllers,world)
        cycle=observations[0].cycle
        if self.start is None and self.driver.current_captured and cycle<=40:
            self.start=cycle
        for i,obs in observations.items():
            scan=base.raycast_scan(obs.pose,self.boxes,stamp=float(cycle),num_rays=256,max_range=10.)
            if self.start is not None and self.arm=='teacher_after':continue
            self.policy.teacher_endpoint=plans[i].endpoint if self.start is not None and self.arm=='project_after' else None
            plans[i]=self.policy.act(obs,scan,self.driver.current_captured)
        return plans,stats


def episode(task):
    arm,c,*folder=task
    dest=OUT/(folder[0] if folder else 'eval')/arm/(c['case']+'.json')
    if dest.exists():return
    cfg=base.settings()
    boxes=read(Path(c['path']))['map']
    if arm in PLANNERS or arm in DIAG:
        p=Planner(arm,boxes) if arm in PLANNERS else Handoff(arm,boxes)
        cfg.update(team_planner=p,search_experiment=p.driver)
    else:
        p=Student(arm)
        cfg.pop('search_experiment')
        cfg.update(direct_policy=p,pursuer_structure='local')
    trace=base.play(c,**cfg)
    lat=[]; reasons=Counter(); first_event=trace['captures'][:1]
    for l in trace['logs']:
        for i,r in l['minco'].items():
            sensor=l['sensor_stats'][i]
            lat.append(sensor['local_decision_ms']+sensor['message_ms']+r['executor_ms']+l['coordination'].get('agent_planning_ms',{}).get(i,0))
            if not r['feasible']:
                flags=[key for key,v in [('speed',r['max_speed']>motion.SPEED+1e-9),('accel',r['max_acceleration']>motion.ACC+1e-9),('obstacle_or_boundary',r['collision'] or r['endpoint_segment_collision'])] if v]
                reasons['+'.join(flags) or 'other']+=1
    save(dest,dict(case=c['case'],seed=c['seed'],opponent=base.OUT.name,**base.geometry.outcome(trace),
        latency=lat,reasons=dict(reasons),first_event=first_event,handoff=getattr(p,'start',None),profile=dict(getattr(p,'profile',{}))))


def run(lane):
    cs=read(OUT/'cases.json')
    arms={'planning':PLANNERS,'motion':STUDENTS,'diagnosis':DIAG}[lane]
    if lane=='motion' and not (OUT/'motion_ready.json').exists():
        subprocess.run([sys.executable,__file__,'fit'],check=True)
        save(OUT/'motion_ready.json',True)
    jobs=[(arm,c) for i,c in enumerate(cs) for arm in arms[i%len(arms):]+arms[:i%len(arms)]]
    with ProcessPoolExecutor(len(os.sched_getaffinity(0))) as pool:
        fs=[pool.submit(episode,j) for j in jobs]
        for n,f in enumerate(as_completed(fs),1):
            f.result()
            save(OUT/(lane+'_status.json'),dict(completed=n,total=len(jobs)))
    rows={arm:[read(OUT/'eval'/arm/(c['case']+'.json')) for c in cs] for arm in arms}
    summary={}
    for arm,rs in rows.items():
        ref=rows[arms[0]]
        result=dict(double=sum(r['captures']==2 for r in rs),first=sum(r['captures']>0 for r in rs),
            paired=paired(rs,ref),collisions=sum(r['collisions'] for r in rs),
            bad_fraction=sum(sum(r['reasons'].values()) for r in rs)/sum(len(r['latency']) for r in rs))
        if lane=='diagnosis':
            assert all(a['first_event']==b['first_event'] and a['handoff']==b['handoff'] for a,b in zip(rs,ref))
            result.update(eligible=sum(r['handoff'] is not None for r in rs),
                converted=sum(r['captures']==2 and r['handoff'] is not None for r in rs))
        if lane=='planning':
            result['phase_totals']={k:sum(r['profile'].get(k,0) for r in rs) for k in rs[0]['profile']}
        summary[arm]=result
    save(OUT/(lane+'_report.json'),summary)


if __name__=='__main__':
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    arg=sys.argv[1]
    if arg=='init':manifest()
    elif arg=='fit':fit()
    elif arg=='timing':
        while not all((OUT/(lane+'_report.json')).exists() for lane in ('planning','motion','diagnosis')):
            time.sleep(20)
        cases=read(OUT/'cases.json')[::8]
        tags=PLANNERS+STUDENTS
        for i,c in enumerate(cases):
            for a in tags[i:]+tags[:i]:episode((a,c,'timing'))
        save(OUT/'fixed_core.json',{a:float(np.percentile(np.concatenate([read(OUT/'timing'/a/(c['case']+'.json'))['latency'] for c in cases]),95)) for a in tags})
    else:run(arg)
