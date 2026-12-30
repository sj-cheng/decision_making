"""Rank frozen student candidates using paired, single-action interventions."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import os
import subprocess
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

_REPO = Path(__file__).resolve().parents[2]
sys.path[1:1] = [str(_REPO / folder) for folder in ("code/legacy_runs", "experiments/E062", "experiments/E070")]

import e70_selective as previous
from e59_search import read, save, paired
from e62_followup import _legal

base = previous.prev
from experiment_paths import output as experiment_output

OUT = experiment_output("E071/main")
DEV = read(previous.last.CASES)
SOURCES = base.TRAIN + base.VALID


def play(case, policy, **extra):
    cfg = base.settings()
    cfg.pop('search_experiment')
    cfg.update(pursuer_structure='local', direct_policy=policy, **extra)
    return base.play(case, **cfg)


class Ranker(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(32,48), nn.LayerNorm(48), nn.SiLU(), nn.Linear(48,1))


class Policy(previous.GoalStudent):
    def __init__(self, model=None, intervention=None):
        super().__init__(True)
        self.model_score = model
        self.intervention = intervention
        self.snapshot = None
        self.applied = False

    def candidate_order(self, obs, delta, duration, logits):
        order = super().candidate_order(obs,delta,duration,logits)
        intervene = self.intervention is not None and self.intervention[:2] == (obs.cycle,obs.agent_id)
        if self.model_score is None and not intervene:
            return order
        frame = self.memory[obs.agent_id].frames[obs.cycle]
        lidar = frame[:256].reshape(8,32).min(1)
        # Local velocity, acceleration, two target reports, teammate relative pose.
        context = np.r_[lidar,obs.velocity,obs.acceleration,frame[263:275],frame[258:260]]
        features = np.column_stack([np.tile(context,(4,1)),delta,duration,logits,np.argsort(order),
                                    np.linalg.norm(delta,axis=1)]).astype('float32')
        if intervene:
            index = self.intervention[2]
            self.snapshot = (features,delta[index].copy(),float(duration[index]))
            return np.r_[index,order[order!=index]]
        scores = self.model_score(torch.from_numpy(features)).flatten().detach().numpy()
        return np.argsort(-scores,kind='stable')

    def act(self, obs, scan, captured):
        failures = self.fallbacks
        plan = super().act(obs,scan,captured)
        if self.intervention and self.intervention[:2] == (obs.cycle,obs.agent_id):
            _,delta,duration = self.snapshot
            self.applied = (self.fallbacks==failures and np.allclose(plan.action,delta,atol=1e-7)
                            and abs(plan.duration-duration)<1e-7)
        return plan


def sample(case):
    dest = OUT/'branches'/(case['case']+'.json')
    if dest.exists():return
    trace = play(case,Policy())
    logs = trace['logs']
    first = next((l['cycle']+1 for l in logs if l['captures']),len(logs))
    rng = np.random.default_rng(case['seed'])
    cycles = {int(rng.integers(min(4,len(logs)-1),min(18,len(logs))))}
    if first+2 < len(logs):
        cycles.add(first+2)
    elif len(logs)>24:
        cycles.add(int(rng.integers(20,len(logs))))
    groups=[]
    for cycle in sorted(cycles):
        agent=int(rng.integers(2))
        rows=[]
        for j in range(4):
            policy=Policy(intervention=(cycle,agent,j))
            branch=play(case,policy)
            features=policy.snapshot[0]
            if j==0:
                reference=features.copy()
            else:
                np.testing.assert_allclose(features,reference,atol=1e-6)
            if policy.applied:
                rows.append(dict(index=j,x=features[j].tolist(),outcome=base.geometry.outcome(branch)))
        groups.append(dict(cycle=cycle,agent=agent,rows=rows))
    save(dest,groups)


def pairs(cases):
    left,right=[],[]
    def utility(row):
        result=row['outcome']
        return (result['captures'], -result['double'] if result['captures']==2 else -result['first'])
    for c in cases:
        for group in read(OUT/'branches'/(c['case']+'.json')):
            for a in group['rows']:
                for b in group['rows']:
                    if utility(a)>utility(b):
                        left.append(a['x'])
                        right.append(b['x'])
    if not left:
        raise RuntimeError('No informative feasible pairs in split')
    return [torch.tensor(x,device='cuda') for x in (left,right)]


def train():
    torch.manual_seed(71)
    a,b=pairs(base.TRAIN)
    va,vb=pairs(base.VALID)
    model=Ranker().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    best=float('inf')
    for epoch in range(40):
        for ix in torch.randperm(len(a),device='cuda').split(64):
            loss=F.softplus(model(b[ix])-model(a[ix])).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            val=F.softplus(model(vb)-model(va)).mean().item()
        if val<best:
            best=val
            torch.save(model.state_dict(),OUT/'best.pt')
    save(OUT/'trained.json',dict(train_pairs=len(a),validation_pairs=len(va),best_loss=best))


def evaluate(task):
    arm,case=task
    dest=OUT/'eval'/arm/(case['case']+'.json')
    if dest.exists():return
    model=None
    if arm=='learned':
        model=Ranker()
        model.load_state_dict(torch.load(OUT/'best.pt',map_location='cpu',weights_only=True))
        model.eval()
    tr=play(case,Policy(model))
    records=[r for l in tr['logs'] for r in l['minco'].values()]
    save(dest,dict(case=case['case'],seed=case['seed'],opponent=previous.OUT.name,
                   **base.geometry.outcome(tr),decisions=len(records),bad=sum(not r['feasible'] for r in records),
                   team_ms=[l['coordination']['team_decision_ms'] for l in tr['logs']]))


def new_cases():
    manifest=OUT/'holdout.json'
    if manifest.exists():return read(manifest)
    rng=np.random.default_rng(71005)
    cases=[]
    for i,c in enumerate(DEV):
        w=read(Path(c['path']))
        points=[]
        while len(points)<4:
            p=rng.uniform(-8.7,8.7,2)
            if _legal(p,np.array(w['map'])) and all(np.linalg.norm(p-q)>=(3 if j<2<=len(points) else 2) for j,q in enumerate(points)):
                points.append(p)
        w['worlds'][0]['initial'][:8]=np.ravel(points).tolist()
        name=f'e71_{i:03}'
        path=OUT/'worlds'/(name+'.json')
        save(path,w)
        cases.append(dict(case=name,path=str(path),seed=int(rng.integers(2**30))))
    save(manifest,cases)
    return cases


def run():
    torch.set_num_threads(1)
    holdout=new_cases()
    save(OUT/'protocol.json',dict(train=len(base.TRAIN),validation=len(base.VALID),dev=len(DEV),new_spawns=len(holdout),
        source='E69 frozen proposals and E70 goal-based continuation',label='feasible single-action interventions; captures then capture time',
        primary='paired 80s double capture, learned vs goal ordering, new spawns on existing layouts'))
    with ProcessPoolExecutor(min(92,len(os.sched_getaffinity(0)))) as pool:
        jobs=[]
        for i,c in enumerate(SOURCES):
            jobs.append(pool.submit(sample,c))
            if i<len(holdout):jobs.append(pool.submit(evaluate,('goal',holdout[i])))
        for i,f in enumerate(as_completed(jobs),1):
            f.result()
            save(OUT/'status.json',dict(phase='branches_and_control',completed=i,total=len(jobs)))
        if not (OUT/'trained.json').exists():
            subprocess.run([sys.executable,__file__,'train'],check=True)
        for i,f in enumerate(as_completed([pool.submit(evaluate,('learned',c)) for c in DEV+holdout]),1):
            f.result()
            save(OUT/'status.json',dict(phase='learned_eval',completed=i,total=len(DEV+holdout)))
    report={}
    for name,cases in [('dev',DEV),('new_spawns',holdout)]:
        rs=[read(OUT/'eval/learned'/(c['case']+'.json')) for c in cases]
        folder=previous.OUT/'eval/goal_checked' if name=='dev' else OUT/'eval/goal'
        ref=[read(folder/(c['case']+'.json')) for c in cases]
        report[name]=dict(paired=paired(rs,ref))
        for arm,rows in [('learned',rs),('goal',ref)]:
            report[name][arm]=dict(double=sum(r['captures']==2 for r in rows),first=sum(r['captures']>0 for r in rows),
                collisions=sum(r['collisions'] for r in rows),infeasible=sum(r['bad'] for r in rows)/sum(r['decisions'] for r in rows),
                p95_ms=float(np.percentile(np.concatenate([r['team_ms'] for r in rows]),95)))
    save(OUT/'report.json',report)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    if sys.argv[1:] == ['train']:train()
    else:run()
