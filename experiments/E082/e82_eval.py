"""Per-node queue, isolated policy state per vehicle, same 200 layouts/starts as E81."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

import os,fcntl,time
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import lru_cache

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "experiments/E082"))

from e82_models import Policy,OUT,OWN,SEEDS,IS_TITAN,e,m,torch,np,causal
from e81_eval import Direct,REPO

class Live:
    def __init__(self,model,g):
        self.model,self.g=model,g
        self.state=None
        self.frames=0
    def advance(self,h):
        z,self.state=self.model.encode(h[:,-1:],self.state)
        self.frames+=1
        self.z=z[:,0]
    def __call__(self,h,x=None):
        if self.g in 'HI':
            self.advance(h)
            p,scores,rank=self.model.generate(self.z)
            return p[:,:,:2],p[:,:,2],p[:,:,3]-.5,rank if self.g=='I' else scores
        z=self.model.rank(self.z,x)
        if self.g=='E':
            base=x[:,:,42]
            v=z.sigmoid()
            return base+.4*(v-v.gather(1,base.argmax(1,keepdim=True)))
        return z

class Planner(e.Driver):
    def __init__(self,c,net,g):
        super().__init__(c,8)
        self.local_only=True
        self.live=Live(net,g)
        self.small=0
        if g!='A':
            self.tag=g
            self.independent_actions=True
            self.net=self.live
    def select(self,obs,pools):
        assert self.live.frames==obs.cycle
        self.live.advance(torch.from_numpy(self.memory[obs.agent_id].sequence(obs.cycle))[None])
        if self.live.g=='A':
            self.budget=4 if self.live.model.gate(self.live.z).sigmoid().item()>.8 else 8
            self.small+=int(self.budget==4)
        return super().select(obs,pools)
    def __call__(self,obs,ctrls,world):
        plans,stats=super().__call__(obs,ctrls,world)
        if self.live.frames<len(self.records):
            h,x,*_=self.records[-1][0]
            assert not len(x)
            self.live.advance(torch.from_numpy(h)[None])
        return plans,stats

def key(g):return {'I':'H','K':'J'}.get(g,g)

@lru_cache(None)
def load(g,s):
    if g in "JK":
        from e82_team import load_team
        return load_team(g,s)
    k="C" if g=="L" else key(g)
    model=Policy(k)
    model.load_state_dict(torch.load(OUT/key(g)/f'{s}.pt',map_location='cpu',weights_only=True)['net'])
    return model.eval()

@torch.inference_mode()
def episode(job):
    g,s,c,cycles=job
    assert g in OWN
    tag=f'{g}_{s}'
    path=OUT/g/'results'/tag/(c['case']+'.json')
    if cycles==80 and path.exists():return g
    net=load(g,s)
    if g in "JK":
        from e82_team import play
        tr,diag=play(g,c,net,cycles)
    else:
        if g in 'HI':
            ps={i:Direct(net) for i in range(2)}
            for p in ps.values():p.model=p.live=Live(net,g)
        else:ps={i:Planner(c,net,g) for i in range(2)}
        tr=m.run(c,2,ps,cycles)
        assert all(p.live.frames==len(tr['logs']) for p in ps.values())
        if g in 'HI':
            diag=dict(checks=sum(p.checks for p in ps.values()),fallbacks=sum(p.fallbacks for p in ps.values()))
        else:
            diag=dict(checks=sum(v[0] for p in ps.values() for v in p.measurements),
                      low=sum(p.small for p in ps.values()),modified=sum(r[2]!=r[3] for r in m.records(ps)))
    latency=[row['sensor_stats'][i]['local_decision_ms']+row['sensor_stats'][i]['message_ms']+a['executor_ms']
             for row in tr['logs'] for i,a in row['minco'].items()]
    assert len(latency)==2*len(tr['logs']) and np.isfinite(latency).all()
    if cycles!=80:return g,s,diag
    e.save(path,dict(case=c['case'],layout=c['layout'],arm=tag,host='secondary' if IS_TITAN else 'primary',
                     latency=latency,**diag,**e.base.geometry.outcome(tr)))
    return g

def cases(split):
    rows=m.cases(split)
    for c in rows:
        c['path']=str(REPO/c['path'])
        assert os.path.isfile(c['path']),c['path']
    return rows

def main(groups):
    assert len(groups)==len(set(groups)) and set(groups)<=set(OWN)
    torch.set_num_threads(1)
    locks=[]
    for g in sorted(groups):
        (OUT/g).mkdir(exist_ok=True,parents=True)
        lock=(OUT/g/'eval.lock').open('a')
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        locks.append(lock)
    rows=cases('test')
    assert len(rows)==len(set(c['case'] for c in rows))==200
    assert not set(c['map_hash'] for c in rows)&{c['map_hash'] for k in ['train','valid'] for c in m.cases(k)}
    while not all((OUT/key(g)/'trained.json').exists() for g in groups):time.sleep(5)
    sample=m.cases('valid')[0]
    sample['path']=str(m.OUT/'valid/worlds'/(sample['case']+'.json'))
    with np.load(m.OUT/'valid/menus'/(sample['case']+'.npz')) as f:
        h=torch.from_numpy(f['h'][:24,-1].reshape(12,2,-1).transpose(1,0,2))
    for g in groups:
        for s in SEEDS:
            if g not in 'JK':causal(load(g,s),h)
    workers=len(os.sched_getaffinity(0))
    print('workers',workers,groups,flush=True)
    with ProcessPoolExecutor(workers) as pool:
        for out in pool.map(episode,[(g,s,sample,5) for g in groups for s in SEEDS]):
            print('preflight',out,flush=True)
        jobs=[(g,s,c,80) for c in rows for s in SEEDS for g in groups]
        print('queue',len(jobs),flush=True)
        totals=dict.fromkeys(groups,0)
        for r in as_completed([pool.submit(episode,j) for j in jobs]):
            g=r.result()
            totals[g]+=1
            if totals[g]%10==0:print(g,totals[g],flush=True)
            if totals[g]==600:
                assert len(list((OUT/g/'results').glob('*/*.json')))==600
                e.save(OUT/g/'done.json',dict(n=600))
if __name__=='__main__':main(sys.argv[1])
