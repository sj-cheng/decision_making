"""Measure attempted MINCO checks, including rejected candidates, at teacher decisions."""
import os, fcntl
from concurrent.futures import ProcessPoolExecutor, as_completed
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

from e81_models import OUT as LAST, m, e, torch, np, IS_TITAN

from experiment_paths import output as experiment_output

OUT = experiment_output("E082", historical=True)

class Probe(e.Driver):
    def __init__(self,c):
        super().__init__(c,8)
        self.local_only=True
        self.attempts=[]

    def __call__(self,obs,ctrls,world):
        ctrl=next(iter(ctrls.values()))
        if not self.attempts:
            original=ctrl._expand
            def expand(node,*args,**kwargs):
                class Tracked(list):
                    def append(self,child):
                        child.attempt=ctrl.evaluations
                        super().append(child)
                node.children=Tracked()
                original(node,*args,**kwargs)
                self.attempts.append([ch.attempt for ch in node.children])
            ctrl._expand=expand
        return super().__call__(obs,ctrls,world)

def job(split,c,smoke=False):
    path=OUT/'attempts'/split/(c['case']+'.npz')
    if path.exists() and not smoke:return
    ps={i:Probe(c) for i in (0,1)}
    tr=m.run(c,2,ps,5 if smoke else 80)
    rows=m.records(ps)
    stamps=[ps[i].attempts[t] for t in range(len(tr['logs'])) for i in (0,1)]
    hit=[]
    for (_,x,j,_,_),times in zip(rows,stamps,strict=True):
        assert len(x)==len(times) and all(0<a<=8 for a in times)
        assert times==sorted(set(times)) and (j>=0)==bool(times)
        hit.append(times[j] if times else 9)
    h=np.stack([r[0] for r in rows])
    indices=np.array([r[2] for r in rows])
    with np.load(m.OUT/split/'menus'/path.name) as f:
        same=np.array_equal(indices,f['j'][:len(rows)]) and np.allclose(h,f['h'][:len(rows)],atol=1e-5)
    if smoke:
        print('budget preflight',hit,same,flush=True)
        assert same
        return
    # Keep observations from this replay so labels never depend on old rollout alignment.
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,h=h,j=indices,attempt=hit,same=same)
    tmp.replace(path)

if __name__=='__main__':
    assert not IS_TITAN
    torch.set_num_threads(1)
    folder=OUT/'attempts'
    for split in ('valid','train'):(folder/split).mkdir(parents=True,exist_ok=True)
    with (folder/'lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        job('valid',m.cases('valid')[0],True)
        jobs=[(split,c) for split in ('valid','train') for c in m.cases(split)]
        assert len(jobs)==300 and len({c['map_hash'] for _,c in jobs})==30
        with ProcessPoolExecutor(len(os.sched_getaffinity(0))) as pool:
            for i,r in enumerate(as_completed([pool.submit(job,*task) for task in jobs]),1):
                r.result()
                if i%5==0:print('budget',i,flush=True)
        e.save(folder/'done.json',dict(cases=len(jobs)))
