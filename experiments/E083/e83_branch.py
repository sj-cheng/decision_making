"""Paired training continuations with common opponent random numbers after the forced action."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

from e83_models import *
from e81_models import OLD
from concurrent.futures import ProcessPoolExecutor,as_completed
DEST=OUT/'branches'
def inputs(split):
    with np.load(OLD/f'B_{split}.npz') as f:
        return [f[k] for k in ('h','b','x','y')]
def schedule():
    h,b,_,y=inputs('train')
    rng=np.random.default_rng(8320)
    critical=(y.max(1).min(1)>0)&(y.sum(2).max(1)==1)
    ids=rng.choice(np.flatnonzero(critical),min(96,critical.sum()),replace=False)
    ids=set(ids)|set(rng.choice(np.flatnonzero(~critical),32,replace=False))
    jobs=[]
    r=0
    for c in cases('train'):
        with np.load(m.OUT/'train/menus'/(c['case']+'.npz')) as f:
            groups=f['groups'];hh=f['h'];xx=f['x']
        for t,i,*js in groups:
            assert np.array_equal(h[r],hh[t*2+i]) and np.array_equal(b[r],xx[t*2+i,js[:4]])
            if r in ids:
                for k in range(8):jobs.append((r,c,int(t),int(i),list(map(int,js)),k))
            r+=1
    assert r==len(h) and len(jobs)==len(ids)*8
    rng.shuffle(jobs)
    return jobs

def branch(job,smoke=False,*,dest=DEST,seed=830000,strict_prefix=False):
    r,c,t,i,ids,k=job
    path=dest/f'{r}_{k}.json'
    if not smoke and path.exists():return
    with np.load(m.OUT/'train/menus'/(c['case']+'.npz')) as f:
        x,h=f['x'][2*t:2*t+2],f['h'][2*t:2*t+2]
    choices={i:ids[k//2],1-i:ids[4+k%2]}
    ps={a:m.planner(c,{(t,a):(j,x[a,j])}) for a,j in choices.items()}
    import network_search_positions as lib
    old=lib.StudentEvader
    class Variant(old):
        counter=0
        def search(self,*args,**kwargs):
            if self.counter==t+1:self._rng=np.random.default_rng(seed+r)
            self.counter+=1
            return super().search(*args,**kwargs)
    lib.StudentEvader=Variant
    try:tr=m.run(c,2,ps,min(80,t+3) if smoke else 80)
    finally:lib.StudentEvader=old
    for a,p in ps.items():
        assert p.applied==[(t,a)]
        np.testing.assert_allclose(p.records[t][0][0],h[a],atol=1e-5,rtol=0)
    if strict_prefix:
        with np.load(m.OUT/'train/menus'/(c['case']+'.npz')) as f:
            ref_h,ref_x,n,j=[f[key] for key in ('h','x','n','j')]
        for b,(hh,xx,_,selected,_) in enumerate(m.records(ps)[:2*(t+1)]):
            np.testing.assert_allclose(hh,ref_h[b],atol=1e-5,rtol=0)
            assert len(xx)==n[b], (r,b,len(xx),n[b])
            np.testing.assert_allclose(xx,ref_x[b,:n[b]],atol=1e-5,rtol=0)
            expected=j[b] if b//2<t else choices[b%2]
            assert selected==expected,(r,b,selected,expected)
    if not smoke:e.save(path,dict(index=r,k=k,t=t,case=c['case'],seed=seed+r,
                                  prefix_checked=strict_prefix,**e.base.geometry.outcome(tr)))
def run():
    assert not IS_TITAN
    torch.set_num_threads(1)
    DEST.mkdir(exist_ok=True)
    jobs=schedule()
    branch(min(jobs,key=lambda j:j[2]),True)
    print('passed preflight',len(jobs),flush=True)
    with ProcessPoolExecutor(len(os.sched_getaffinity(0))) as pool:
        for i,f in enumerate(as_completed([pool.submit(branch,j) for j in jobs]),1):
            f.result()
            if i%10==0:print(i,flush=True)
    e.save(DEST/'done.json',dict(n=len(jobs)))
if __name__=='__main__':
    with guard('branch'):run()
