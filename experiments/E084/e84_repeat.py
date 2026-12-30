"""Replay E79 on its original host, without mixing partially verified peer results."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

from e84_data import *

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "experiments/E083"))

import e83_branch as branch

def replay(job,k):
    r,c,t,_,_,a=job
    dest=OUT/f'repeat{k}'
    seed=840000+k*10000
    try:
        branch.branch(job,dest=dest,seed=seed,strict_prefix=True)
        q=e.read(dest/f'{r}_{a}.json')
        assert (q['index'],q['case'],q['k'],q['t'],q['seed'],q['prefix_checked'])==(r,c['case'],a,t,seed+r,True)
    except (AssertionError,IndexError) as exc:
        e.save(OUT/'mismatch'/f'{k}_{r}_{a}.json',dict(case=c['case'],cycle=t,error=repr(exc)))
        return False
    return True

def run():
    assert not IS_TITAN
    verify()
    jobs=branch.schedule()
    ids={r for r,*_ in jobs}
    assert len(ids)==128 and {(j[0],j[-1]) for j in jobs}=={(r,k) for r in ids for k in range(8)}
    keys={f'{r}_{a}.json' for r in ids for a in range(8)}
    assert {p.name for p in (PREV/'branches').glob('*_*.json')}==keys
    with ProcessPoolExecutor(min(24,len(os.sched_getaffinity(0)))) as pool:
        trial=next(j for j in jobs if j[0]==402 and j[-1]==1)
        pool.submit(branch.branch,trial,True,seed=840000,strict_prefix=True).result()
        print('verified intervention',trial[0],trial[-1])
        for k in range(2):
            dest=OUT/f'repeat{k}'
            dest.mkdir(exist_ok=True)
            failures=[]
            tasks={pool.submit(replay,j,k):(j[0],j[-1]) for j in jobs}
            for i,f in enumerate(as_completed(tasks),1):
                if not f.result():
                    failures.append(tasks[f])
                    print('failed prefix',tasks[f])
                if i%8==0:print(time.ctime(),k,i,'failures',len(failures))
            e.save(OUT/f'repeat{k}-missing.json',failures)
            if failures:raise RuntimeError('Failed replay checks, withholding completion')
            assert {p.name for p in dest.glob('*_*.json')}==keys
            e.save(dest/'done.json',dict(n=len(keys),prefix_checked=True))

if __name__=='__main__':
    with lock('E-repeats'):run()
