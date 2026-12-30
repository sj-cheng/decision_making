"""E74_a: learn pre-check feasibility and paired continuation value separately."""
import os
import sys
import subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

_REPO = Path(__file__).resolve().parents[2]
sys.path[1:1] = [str(_REPO / folder) for folder in ("experiments/E060", "experiments/E074", "code/legacy_runs")]

import e74_candidates as last
import network_geometry_experiment as legacy
from network_search_positions import Setup
from e60_motion import evaluate_minco_endpoint
from e59_search import read,save,paired

base=last.base
from experiment_paths import output as experiment_output

OUT = experiment_output("E074/A", historical=True)
SEEDS=(741,742,743)


def features(obs,p,opt,duration):
    moving=opt!=3 and np.linalg.norm(p-obs.pose)>1e-6
    return np.r_[legacy.encode(obs,p,opt),obs.velocity,obs.acceleration,duration,float(moving)].astype('float32')


def check(ctrl,obs,p,opt,duration):
    moving=opt!=3 and np.linalg.norm(p-obs.pose)>1e-6
    for flag in ((True,False) if moving else (False,)):
        tr=evaluate_minco_endpoint(obs.pose,p,duration=duration,start_velocity=obs.velocity,
            start_acceleration=obs.acceleration,max_speed=ctrl.max_speed,max_acceleration=ctrl.max_acceleration,
            proxy=obs.local_map,continuous_speed=ctrl.shared_speed,continuous_acceleration=True,pass_through=flag)
        if tr['feasible'] and obs.local_map.path_safe(tr['positions']) and ctrl._can_brake(obs.local_map,tr):
            return True,flag
    return False,False


class Sampler(last.Planner):
    def __init__(self,case,force=None):
        super().__init__('reuse',read(Path(case['path']))['map'],case['seed'],0.)
        self.old_rank=Setup('rank3')
        self.rng=np.random.default_rng(case['seed'])
        self.rows=[]
        self.force=force
        self.choices=[]
        self.applied=False

    def select(self,obs,pools):
        chosen=self.first.shortlist(obs,pools)
        if self.force or obs.cycle%5!=self.offset or obs.agent_id!=obs.cycle%2:return chosen
        ctrl=self.ctrls[obs.agent_id]
        brakes=ctrl._braking_actions(obs)
        ranked=dict(self.old_rank.shortlist(obs,pools))
        for opt,points in pools:
            feasible=[]
            for k,p in enumerate(points):
                duration=brakes[k][1] if opt==3 and k<len(brakes) else ctrl.duration
                x=features(obs,p,opt,duration)
                ok,flag=check(ctrl,obs,p,opt,duration)
                self.rows.append((x,ok))
                if ok:
                    feasible.append(dict(x=x.tolist(),endpoint=np.asarray(p).tolist(),duration=float(duration),flag=bool(flag),
                        pose=obs.pose.tolist(),agent=obs.agent_id,t=obs.cycle))
            if opt==3 or len(feasible)<2:continue
            a=feasible[0]
            b=min(feasible,key=lambda row:next((j for j,p in enumerate(ranked[opt]) if np.allclose(p,row['endpoint'])),100))
            disagreement=a is not b
            if not disagreement:b=feasible[int(self.rng.integers(1,len(feasible)))]
            self.choices.append((disagreement,[a,b]))
        return chosen

    def __call__(self,obs,ctrls,world):
        self.ctrls=ctrls
        plans,stats=super().__call__(obs,ctrls,world)
        r=self.force
        if r and obs[0].cycle==r['t']:
            agent=r['agent'];pose=obs[agent].pose
            np.testing.assert_allclose(pose,r['pose'],atol=1e-6)
            end=np.array(r['endpoint'])
            plans[agent]=base.LocalPlan(agent,end,end-pose,0.,0,-1,True,r['duration'],r['flag'])
            self.applied=True
        return plans,stats


def play(case,p):
    cfg=base.settings()
    cfg.update(team_planner=p,search_experiment=p.driver)
    return base.play(case,**cfg)


def collect(case):
    path=OUT/'labels'/(case['case']+'.npz')
    if path.exists():return
    p=Sampler(case)
    p.offset=int(case['seed'])%5
    play(case,p)
    x,y=zip(*p.rows) if p.rows else ([],[])
    pairs=[];outcomes=[]
    # One representative ordinary pair and one disagreement per case when available.
    for group in (False,True):
        choices=[v for diff,v in p.choices if diff==group]
        if not choices:continue
        actions=choices[int(p.rng.integers(len(choices)))]
        result=[]
        for row in actions:
            replay=Sampler(case,row)
            tr=play(case,replay)
            assert replay.applied
            s=base.geometry.outcome(tr)
            result.append([s['captures'],s['first'],s['double']])
        pairs.append([r['x'] for r in actions]);outcomes.append(result)
    base.dump_rows(path,x=np.asarray(x,np.float32).reshape(-1,40),y=np.asarray(y,np.float32),
        pairs=np.asarray(pairs,np.float32).reshape(-1,2,40),outcomes=np.asarray(outcomes,np.float32).reshape(-1,2,3))


class Scorer(nn.Module):
    def __init__(self,width,context=False):
        super().__init__()
        self.embed=nn.Sequential(nn.Linear(width,96),nn.LayerNorm(96),nn.SiLU())
        self.attn=nn.MultiheadAttention(96,4,batch_first=True) if context else None
        self.head=nn.Sequential(nn.Linear(96,64),nn.SiLU(),nn.Linear(64,1))

    def forward(self,x,mask=None):
        h=self.embed(x)
        if self.attn is not None:
            h=h+self.attn(h,h,h,key_padding_mask=None if mask is None else ~mask,need_weights=False)[0]
        return self.head(h).squeeze(-1)


def train_old():
    split=read(legacy.OUT/'nar_manifest.json')
    valid=[v.cuda() for v in legacy.data(split['valid'])]
    metrics=[]
    for n in (.5,1.):
        data=[v.cuda() for v in legacy.data(split['train'][::2] if n==.5 else split['train'])]
        for seed in SEEDS:
            for kind in ('mlp','set'):
                torch.manual_seed(seed)
                model=Scorer(34,kind=='set').cuda()
                opt=torch.optim.AdamW(model.parameters(),lr=.0005)
                for step in range(1,901):
                    ix=torch.randint(len(data[0]),(64,),device='cuda')
                    def objective(x,y,m):
                        return -(model(x,m).masked_fill(~m,-1e9).log_softmax(-1)*y).sum(-1).mean()
                    loss=objective(*(v[ix] for v in data))
                    opt.zero_grad();loss.backward();opt.step()
                    if step in (300,900):
                        with torch.no_grad():
                            score=sum(float(objective(*batch))*len(batch[0]) for batch in zip(*(v.split(128) for v in valid)))/len(valid[0])
                        name=f'{kind}_{n}_{step}_{seed}'
                        torch.save(model.state_dict(),OUT/(name+'.pt'))
                        metrics.append(dict(name=name,loss=score,seed=seed,kind=kind))
                        save(OUT/'old_grid.json',metrics)
    best={kind:min((r for r in metrics if r['kind']==kind),key=lambda r:r['loss'])['name'] for kind in ('mlp','set')}
    save(OUT/'selected.json',best)


def dataset(cases):
    buckets=[[] for _ in range(4)]
    for c in cases:
        with np.load(OUT/'labels'/(c['case']+'.npz')) as f:
            for b,k in zip(buckets,('x','y','pairs','outcomes')):b.append(f[k])
    return [torch.tensor(np.concatenate(b),device='cuda') for b in buckets]


def train_new():
    train=dataset(base.TRAIN);valid=dataset(base.VALID)
    for head in ('feas','value'):
        for seed in SEEDS:
            torch.manual_seed(seed)
            model=Scorer(40).cuda()
            opt=torch.optim.AdamW(model.parameters(),lr=.0004)
            def build(data):
                x,y,p,o=data
                if head=='feas':return x,y
                # Lexicographic preference: more captures first, then earlier capture.
                u=o[:,:,0]+.005*(80-torch.where(o[:,:,0]==2,o[:,:,2],o[:,:,1]))
                keep=u[:,0]!=u[:,1]
                return p[keep],(u[keep,0]>u[keep,1]).float()
            def loss(x,y):
                score=model(x)
                if head=='value':score=score[:,0]-score[:,1]
                return F.binary_cross_entropy_with_logits(score,y)
            x,y=build(train);vx,vy=build(valid)
            assert len(x) and len(vx),head
            best=float('inf')
            for k in range(600):
                ix=torch.randint(len(x),(128,),device='cuda')
                l=loss(x[ix],y[ix]);opt.zero_grad();l.backward();opt.step()
                if (k+1)%50==0:
                    with torch.no_grad():v=sum(float(loss(a,b))*len(a) for a,b in zip(vx.split(512),vy.split(512)))/len(vx)
                    if v<best:
                        best=v
                        torch.save(model.state_dict(),OUT/f'{head}_{seed}.pt')
            save(OUT/f'{head}_{seed}.json',dict(train=len(x),valid=len(vx),validation=best))


class Planner(last.Planner):
    def __init__(self,arm,budget,case):
        super().__init__('rank' if arm=='old_rank' else 'reuse',read(Path(case['path']))['map'],case['seed'],0.)
        self.variant_name=arm;self.budget=budget;self.nets={}
        keys={'dual':['feas','value'],'feas':['feas'],'value':['value'],'mlp':['mlp'],'set':['set']}.get(arm,[])
        for key in keys:
            net=Scorer(34 if key in ('mlp','set') else 40,key=='set')
            if key in ('mlp','set'):name=read(OUT/'selected.json')[key]
            else:name=f'{key}_741'  # prespecified deployment seed
            net.load_state_dict(torch.load(OUT/(name+'.pt'),map_location='cpu',weights_only=True))
            self.nets[key]=net.eval()

    @torch.inference_mode()
    def select(self,obs,pools):
        self.ctrls[obs.agent_id].high_simulations=self.budget
        if not self.nets:return super().select(obs,pools)
        ranked=[]
        for opt,pts in pools:
            if opt==3 or len(pts)<=3:
                ranked.append((opt,pts));continue
            x=torch.from_numpy(np.stack([features(obs,p,opt,2.) for p in pts]))[None]
            if self.variant_name in ('mlp','set'):
                score=self.nets[self.variant_name](x[:,:,:34])[0]
            else:
                quality=self.nets['value'](x)[0] if 'value' in self.nets else torch.zeros(len(pts))
                chance=self.nets['feas'](x)[0].sigmoid() if 'feas' in self.nets else torch.ones(len(pts))
                score=quality.log_softmax(0)+chance.clamp_min(.001).log()
            order=torch.argsort(score,descending=True,stable=True).tolist()[:3]
            if self.variant_name=='dual':
                rest=[i for i in range(len(pts)) if i not in order[:2]]
                order[2]=min(rest,key=lambda i:abs(float(chance[i])-.5))
            ranked.append((opt,[pts[i] for i in order]))
        return ranked

    def __call__(self,obs,ctrls,world):
        self.ctrls=ctrls
        return super().__call__(obs,ctrls,world)


def evaluate(task):
    arm,budget,c,folder=task
    dest=OUT/folder/f'{arm}_{budget}'/(c['case']+'.json')
    if dest.exists():return
    p=Planner(arm,budget,c);tr=play(c,p);lat=[]
    for l in tr['logs']:
        for i,r in l['minco'].items():
            s=l['sensor_stats'][i]
            lat.append(s['local_decision_ms']+s['message_ms']+r['executor_ms']+l['coordination']['agent_planning_ms'][i])
    save(dest,dict(case=c['case'],seed=c['seed'],opponent=base.OUT.name,**base.geometry.outcome(tr),lat=lat))


def make_cases():
    path=OUT/'cases.json'
    if path.exists():return read(path)
    rng=np.random.default_rng(74101);cs=[]
    for i,c in enumerate(last.cases()):
        w=read(Path(c['path']));pts=[]
        while len(pts)<4:
            p=rng.uniform(-8.7,8.7,2)
            if last.old._legal(p,np.asarray(w['map'])) and all(np.linalg.norm(p-q)>=(3 if j<2<=len(pts) else 2) for j,q in enumerate(pts)):pts.append(p)
        name=f'e74a_{i:03}';file=OUT/'worlds'/(name+'.json')
        w['worlds'][0]['initial'][:8]=np.ravel(pts).tolist()
        save(file,w);cs.append(dict(case=name,path=str(file),seed=int(rng.integers(2**30))))
    save(path,cs);return cs


def timed(spec):
    core,c,arms,budgets=spec
    os.sched_setaffinity(0,{core})
    for b in budgets:
        for a in arms:evaluate((a,b,c,'timing'))


def lane(name):
    cores=sorted(os.sched_getaffinity(0))
    cs=read(OUT/'cases.json')
    if name=='collect':
        with ProcessPoolExecutor(len(cores)) as pool:
            list(pool.map(collect,base.TRAIN+base.VALID))
        if not all((OUT/f'{h}_{s}.json').exists() for h in ('feas','value') for s in SEEDS):
            subprocess.run([sys.executable,__file__,'newfit'],check=True)
        arms=['feas','value','dual']
    elif name=='archive':
        if not (OUT/'selected.json').exists():
            subprocess.run([sys.executable,__file__,'oldfit'],check=True)
        arms=['mlp','set']
    else:arms=['reuse','old_rank']
    tasks=[(a,b,c,'eval') for c in cs for b in (8,12) for a in arms]
    with ProcessPoolExecutor(len(cores)) as pool:
        for i,f in enumerate(as_completed([pool.submit(evaluate,t) for t in tasks]),1):
            f.result()
            save(OUT/(name+'_status.json'),dict(finished=i,total=len(tasks)))
    layouts={}
    for c in cs:layouts.setdefault(str(read(Path(c['path']))['map']),c)
    with ProcessPoolExecutor(len(layouts)) as pool:
        list(pool.map(timed,[(cores[i],c,arms[i%len(arms):]+arms[:i%len(arms)],(8,12)) for i,c in enumerate(layouts.values())]))
    save(OUT/(name+'_done.json'),True)
    if all((OUT/(n+'_done.json')).exists() for n in ('archive','collect','controls')):
        result={}
        for b in (8,12):
            def rows(a):return [read(OUT/'eval'/f'{a}_{b}'/(c['case']+'.json')) for c in cs]
            for a in ('reuse','old_rank','mlp','set','feas','value','dual'):
                rs=rows(a)
                latency=np.concatenate([read(OUT/'timing'/f'{a}_{b}'/(c['case']+'.json'))['lat'] for c in layouts.values()])
                result[f'{a}_{b}']=dict(double=sum(r['captures']==2 for r in rs),first=sum(r['captures']>0 for r in rs),collisions=sum(r['collisions'] for r in rs),
                    p95_ms=float(np.percentile(latency,95)),vs_geometry=paired(rs,rows('reuse')),vs_old_rank=paired(rs,rows('old_rank')))
        save(OUT/'report.json',result)


if __name__=='__main__':
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    cmd=sys.argv[1]
    if cmd=='init':
        cs=make_cases()
        save(OUT/'protocol.json',dict(cases=len(cs),budgets=[8,12],arms=['reuse','old_rank','mlp','set','feas','value','dual'],
            label_cases=[c['case'] for c in base.TRAIN+base.VALID],seeds=SEEDS,primary='paired double captures and single-car P95',
            calibration='disjoint training and validation starts; new evaluation spawns on existing layouts',dual='one uncertainty slot per eligible option',
            architecture='half/full archived training cases x 300/900 updates x MLP/set-attention x 3 seeds; validation-selected checkpoints',
            limitations='closed-loop dual heads seed 741; time windows run on shared host'))
    elif cmd=='oldfit':train_old()
    elif cmd=='newfit':train_new()
    else:lane(cmd)
