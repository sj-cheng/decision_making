"""Paired interventions on four-second tactical goals. No intervention on test maps."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

from e86_data import *
from e85_eval import RoutePlanner,trained
from e84_data import archive
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib

class Commit(RoutePlanner):
    def advance(self,o):
        super().advance(o)
        if o.cycle==self.t:
            v=self.goal-o.pose
            a=self.angle
            if a:
                if np.linalg.norm(v)<.3:v=np.array([np.cos(o.heading),np.sin(o.heading)])
                v=v*max(1.,1.5/np.linalg.norm(v))
                v=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])@v
            self.request=np.clip(o.pose+v,-9,9)
        if self.t<=o.cycle<self.t+4:
            self.goal=self.request.copy()
            self.rows[-1]=self.goal

def dest(c,t,k):return OUT/'branches'/c['case']/f'{t}_{k}.npz'

@torch.inference_mode()
def branch(c,t,k,trial=False):
    torch.manual_seed(c['seed'])
    ps={i:Commit(c,'B1',trained('B1',SEEDS[c['seed']%3])) for i in (0,1)}
    for i,p in ps.items():
        p.t=t
        p.angle=(0,1.15,-1.15)[(k//3 if i==0 else k%3)]
    tr=m.run(c,2,ps,t+3 if trial else 80)
    T=len(tr['logs'])
    h=np.array([r[0] for r in m.records(ps)]).reshape(T,2,4,432)
    x=np.array([r['pursuers']+r['targets'] for r in tr['logs']])
    prefix=hashlib.sha256(h[:t+1].tobytes()+x[:t].tobytes()).hexdigest()
    data=dict(prefix=prefix,eligible=T>t,n=T)
    if T>t:
        req=np.stack([p.request for p in ps.values()])
        y=np.array([x[min(t+i-1,T-1)] for i in [1,2,4,8]])
        data.update(h=h[t],goal=req,win=int(len(tr['captures'])==2),
            future=y,valid=t+np.array([1,2,4,8])<=T,
            actual=np.array([tr['logs'][t]['plans'][str(i)]['endpoint'] for i in (0,1)]))
        assert np.isfinite(req).all() and np.isfinite(y).all()
    if not trial:archive(dest(c,t,k),**data)
    return prefix,T>t

def run(pool):
    verify()
    cs=cases('train')+cases('valid')
    smoke=[pool.submit(branch,cs[-1],1,k,True) for k in (0,1,3)]
    checks=[f.result() for f in smoke]
    assert len(set(checks))==1 and checks[0][1]
    print('paired prefix preflight passed')
    # Same split, start and time across all nine joint requests.
    for stage in range(2):
        groups=[(c,int(np.random.default_rng(c['seed']).integers(1,18)) if not stage else
                 int(np.random.default_rng(c['seed']).integers(18,50))) for c in cs]
        jobs=[(c,t,k) for c,t in groups for k in range(9) if not dest(c,t,k).exists()]
        print(time.ctime(),stage,'pending',len(jobs))
        for i,f in enumerate(as_completed([pool.submit(branch,*j) for j in jobs]),1):
            f.result()
            if i%20==0:print(time.ctime(),stage,i,len(jobs))
        kept=[]
        for c,t in groups:
            keys=set()
            for k in range(9):
                with np.load(dest(c,t,k)) as z:keys.add((str(z['prefix']),bool(z['eligible'])))
            assert len(keys)==1,(c['case'],t,keys)
            if keys.pop()[1]:kept.append((c['case'],t))
        e.save(OUT/'branches'/f'stage{stage}.json',dict(eligible=kept,total=len(groups)))
if __name__=='__main__':
    with ProcessPoolExecutor(len(os.sched_getaffinity(0))) as p:run(p)
