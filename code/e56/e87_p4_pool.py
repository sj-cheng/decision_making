"""Run paired tree and fixed-budget groups under one CPU admission controller."""
import time, sys, os, traceback
from collections import Counter, deque
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import multiprocessing as mp
from pathlib import Path
import e87_p4_eval as ev
from e87_p4_train import ROOT,r,torch
from e87_r_cpu import usage,apply

def timed(ctx,arm,weight,digest):
    factory(ctx,arm,weight,digest)
    cls=ev.sim.Pursuer
    def build(*args):
        car=cls(*args)
        propose=car.propose
        def measured(*arg):
            t=time.perf_counter()
            plan,motion,info=propose(*arg)
            info['total_ms']=(time.perf_counter()-t)*1000.
            return plan,motion,info
        car.propose=measured
        return car
    ctx.enter_context(patch.object(ev.sim,'Pursuer',build))

def run(j):
    with patch.object(ev,'setup',timed):
        return ev.run(j)

# Keep the unwrapped factory accessible within the measured dispatcher.
factory=ev.setup

def main():
    import e87_p4_nte
    e87_p4_nte.warmup()
    tasks={g:ev.jobs(g) for g in ('tree','dev')}
    results={g:{j[1]:Counter() for j in items} for g,items in tasks.items()}
    errors={g:[] for g in tasks}
    pending={}
    q=deque()
    for k in range(len(tasks['dev'])):
        if k<len(tasks['tree']):q.append(tasks['tree'][k])
        q.append(tasks['dev'][k])
    start=time.time()
    now=start
    last=usage()
    n=len(os.sched_getaffinity(0))
    limit=2
    def report():
        for g,items in tasks.items():
            dst=ROOT/'eval'/g
            total=len(items)
            done=sum(v['games'] for v in results[g].values())
            r.write(dst/'progress.json',dict(time=time.time(),start=start,total=total,
                 live=sum(j[0]==g for j in pending.values()),completed=done,failures=errors[g],
                 scores=results[g],shared_limit=limit))
            if total==done and not (dst/'scores.json').exists():r.write(dst/'scores.json',results[g])
    for g in tasks:
        f=ROOT/'eval'/g/'runtime.json'
        versions={p:r.sha(Path(p)) for p in ('e87_p4_pool.py','../solvers/disc_geometry.py',
           '../solvers/e50_distributed_geometry.py','../solvers/e52_hmcts.py','e87_p4_safety.py')}
        if f.exists():assert r.read(f)==versions
        else:r.write(f,versions)
    report()
    with ProcessPoolExecutor(90,mp_context=mp.get_context('fork')) as pool:
        while pending or q:
            while q and len(pending)<limit:
                j=q.popleft()
                pending[pool.submit(run,j)]=j
            done,_=wait(pending,timeout=2,return_when=FIRST_COMPLETED)
            for f in done:
                j=pending.pop(f)
                try:
                    arm,score=f.result()
                    results[j[0]][arm].update(score)
                except Exception:
                    traceback.print_exc()
                    errors[j[0]].append((j[1],j[2]['case']))
                    if len(errors[j[0]])>6:raise
            if time.time()-now>3:
                cur=usage()
                busy=1.-(cur[1]-last[1])/max(1,cur[0]-last[0])
                now=time.time()
                last=cur
                cap=90
                fair=r.read(ROOT/'eval/fair/progress.json')
                if fair['completed']<fair['total']:
                    cap=max(2,90-min(90,fair['total']-fair['completed'])-40)
                elif not (ROOT/'split_ready.json').exists():cap=48
                limit=min(cap,max(2,limit+min(6,round((.959-busy)*n))))
                apply(list(pool._processes),limit if len(pending)>limit else n)
            report()
    assert not any(errors.values())
    print('complete',results)
if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    main()
