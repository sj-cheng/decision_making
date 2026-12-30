"""P07 CPU pool. Only publishes complete episodes following a local 100 Hz audit."""
import multiprocessing as mp
import os
import platform
import random
import sys
import time
import traceback
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED

import torch
import numpy as np
from e87_r_cpu import usage, apply
from episode import HOST, ROOT, HERE, ARMS, CASES, PEER, one, sha, read, write


def run():
    path=ROOT/'meta/plan.json'
    plan=read(path)
    revision=sha(path)
    for f,h in plan['files'].items():
        assert sha(ROOT/f)==h, f
    assert sha(PEER)==read(PEER.parent/'done.json')['model_sha256']
    assert plan['arms']==ARMS and set(plan['assignment'])==set(ARMS)
    cpus=len(os.sched_getaffinity(0))
    cap=min(56 if HOST=='titan' else 108,cpus)
    jobs=[]
    counts=Counter()
    rng=random.Random(877103)
    cases=list(CASES)
    rng.shuffle(cases)
    for case in cases:
        names=[name for name in ARMS if plan['assignment'][name][case]==HOST]
        rng.shuffle(names)
        for name in names:
            jobs.append((name,case,revision))
            counts[name]+=1
    assert len(jobs)==plan['totals'][HOST]
    jobs=deque(jobs)
    scores={name:Counter() for name in counts}
    live, retries, errors={},Counter(),[]
    start=last=progress=time.time()
    previous=usage()
    busy=None
    limit=cap if HOST=='titan' else min(6,cap)
    target=ROOT/'meta'/f'{HOST}-progress.json'
    env=dict(python=sys.version, torch=torch.__version__, numpy=np.__version__, platform=platform.platform(),
             cpu=next(x.split(':')[-1].strip() for x in open('/proc/cpuinfo') if x.startswith('model name')),
             argv=sys.argv, cwd=str(os.getcwd()), cpus=cpus, host=HOST, plan=revision,
             source=sha(HERE/'evaluate.py'), target_load=1.0 if HOST=='titan' else .965)
    write(ROOT/'meta'/f'{HOST}-runtime.json',env)

    def status(state):
        d=dict(state=state,host=HOST,start=start,time=time.time(),revision=revision,limit=limit,
               busy=busy,live=len(live),total=sum(counts.values()),queued=len(jobs),
               completed=sum(x['games'] for x in scores.values()),retries=sum(retries.values()),
               errors=errors,counts=counts,scores=scores,live_by_arm=Counter(j[0] for j in live.values()))
        write(target,d)
        return d

    print(time.ctime(),'scheduled',counts,flush=True)
    status('starting')
    with ProcessPoolExecutor(cap,mp_context=mp.get_context('fork')) as pool:
        while jobs or live:
            now=time.time()
            if now-last>=3:
                cur=usage()
                busy=1-(cur[1]-previous[1])/max(1,cur[0]-previous[0])
                previous,last=cur,now
                if HOST=='main':
                    limit=max(1,min(cap,limit+min(9,round((.965-busy)*cpus))))
                    apply(list(pool._processes),limit if len(live)>limit else cpus)
            while jobs and len(live)<limit:
                job=jobs.popleft()
                live[pool.submit(one,job)]=job
            if now-progress>=2:
                status('running')
                progress=now
            ready,_=wait(live,timeout=1,return_when=FIRST_COMPLETED)
            for f in ready:
                job=live.pop(f)
                name,case,_=job
                try:
                    row=f.result()
                except Exception:
                    traceback.print_exc()
                    retries[job]+=1
                    if retries[job]<3:
                        jobs.append(job)
                    else:
                        errors.append([name,case])
                    status('incomplete')
                    if len(errors)>=5:
                        raise
                    continue
                scores[name].update(row)
                if row['replay_mismatch']:
                    print('mean replay mismatch',name,case)
                if scores[name]['games']==counts[name]:
                    print(time.ctime(),name,dict(scores[name]),flush=True)
    d=status('failed' if errors else 'complete')
    assert not errors and d['completed']==d['total']
    write(ROOT/'meta'/f'{HOST}-scores.json',scores)
    print(time.ctime(),HOST,'complete',d['completed'])
