"""Shared CPU queue. Resume only complete, atomically written results."""
import fcntl
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
import torch

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

import e79_comm as m
from e79_comm import OUT, e


def execute(job):
    kind,c,*args=job
    if kind=='baseline':
        m.evaluate(c,'set8',args[0],{i:m.planner(c) for i in range(2)})
    elif kind=='collect':
        m.collect(c,*args)
    elif kind=='branch':
        m.branch(c,*args)
    else:
        raise ValueError(kind)


def batch(pool,fn,jobs,name):
    start=time.time()
    total=len(jobs)
    print(name,total,'jobs',flush=True)
    status=OUT/'status'/(name+'.json')
    e.save(status,dict(total=total,done=0))
    futures={pool.submit(fn,job):job for job in jobs}
    for count,f in enumerate(as_completed(futures),1):
        try:f.result()
        except Exception:
            print('failed',futures[f],flush=True)
            for other in futures:other.cancel()
            raise
        if count==total or count%10==0 or count<5:
            elapsed=round(time.time()-start,2)
            print(name,count,total,elapsed,flush=True)
            e.save(status,dict(total=total,done=count,elapsed=elapsed))


def report(arms):
    cs=m.cases('test')
    summary={}
    def load(arm):
        rows=[e.read(OUT/'results'/arm/(c['case']+'.json')) for c in cs]
        assert all(r['case']==c['case'] and r['layout']==c['layout'] for r,c in zip(rows,cs))
        return rows
    def wins(rows):
        return np.array([int(r['captures']==2) for r in rows])
    for arm in arms:
        rows=load(arm)
        base=load('set8_p2')
        delta=wins(rows)-wins(base)
        by_map=np.array([delta[[r['layout']==k for r in rows]].mean() for k in range(20)])
        ci=np.quantile(np.random.default_rng(7901).choice(by_map,(20000,20)).mean(1),[.025,.975])
        summary[arm]=dict(n=len(rows),double=int(wins(rows).sum()),wins_vs_p2=int(sum(delta>0)),
             losses_vs_p2=int(sum(delta<0)),map_interval=ci.tolist(),
             p95_ms=float(np.percentile(np.concatenate([r['latency'] for r in rows]),95)))
    return summary


def cohort(pool):
    jobs=[('collect',c,s) for s in ('train','valid') for c in m.cases(s)]
    jobs.extend(('baseline',c,p) for p in m.PERIODS for c in m.cases('test'))
    np.random.default_rng(7901).shuffle(jobs)
    batch(pool,execute,jobs,'communication')
    e.save(OUT/'communication.json',report([f'set8_p{p}' for p in m.PERIODS]))
    jobs=[]
    for split in ('train','valid'):
        for c in m.cases(split):
            with np.load(OUT/split/'menus'/(c['case']+'.npz')) as f:
                for t in f['groups'][:,0]:
                    for k in range(1,8):
                        if not m.branch_path(c,split,int(t),k).is_file():
                            jobs.append(('branch',c,split,int(t),k))
    np.random.default_rng(7902).shuffle(jobs)
    batch(pool,execute,jobs,'branches')
    e.save(OUT/'branches_done.json',dict(complete=True))


if __name__=='__main__':
    torch.set_num_threads(1)
    with (OUT/'cpu.lock').open('a') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0))) as pool:
            cohort(pool)
