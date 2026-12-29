"""Collect paired local decisions on two disjoint shard ranges, published atomically."""
import os,time,traceback,math
from collections import Counter,deque
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import multiprocessing as mp
from pathlib import Path
import numpy as np
import torch
import e87_p5_branches as b
from e87_r_cpu import usage,apply
from e87_r_maps import HOST,TITAN,read,sha,write
OUT=b.OUT
CUT=1360
def manifest():
    sources=['e87_p5_collect.py','e87_p5_branches.py','e87_p4_branches.py','e87_p4_value.py','e87_p4_safety.py',
        'e87_p3_speed.py','e87_body.py','e87_body_motion.py','e87_link.py','e87_p0.py','e87_r_teacher.py','e87_body_batch.py',
        'e87_r_maps.py','e86_accel.py','../solvers/disc_geometry.py']
    return dict(shards=b.N,cut=CUT,count=b.COUNT,features=list(b.FEATURE_NAMES),schedule=sha(b.r.PREV/'schedule.json'),
        dev=sha(b.DEV),v1=sha(b.MODEL),policy=sha(b.ROOT.parent/'models/771.pt'),files={f:sha(Path(f)) for f in sources})
def collect():
    b.setup_jobs()
    assert b.N==2000 and b.COUNT==10
    ident=OUT/'manifest.json'
    if ident.exists(): assert read(ident)==manifest()
    else:write(ident,manifest())
    first,end=(CUT,b.N) if TITAN else (0,CUT)
    q=deque(range(first,end))
    attempts=Counter()
    live={}
    completed={}
    failed=[]
    start=last=time.time()
    old=usage()
    total=len(os.sched_getaffinity(0))
    cap=min(total,52 if TITAN else 106)
    limit=24 if TITAN else 3
    busy=0
    def status():
        row=dict(host=HOST,start=start,time=time.time(),first=first,end=end,remaining=len(q),shards=len(completed),
            states=len(completed)*b.COUNT,goal=(end-first)*b.COUNT,branches=sum(completed.values()),live=len(live),
            limit=limit,busy=round(busy,3),failures=failed,attempts=sum(attempts.values()),manifest=sha(ident))
        write(OUT/(HOST+'.json'),row)
        return row
    print('start',status())
    with ProcessPoolExecutor(cap,mp_context=mp.get_context('fork')) as pool:
        while q or live:
            while q and len(live)<limit:
                k=q.popleft()
                live[pool.submit(b.collect,k)]=k
            done,_=wait(live,timeout=2,return_when=FIRST_COMPLETED)
            for f in done:
                k=live.pop(f)
                try:completed[k]=f.result()
                except Exception:
                    attempts[k]+=1
                    traceback.print_exc()
                    if attempts[k]<=2:q.append(k)
                    else:failed.append(k)
                    if len(attempts)>=10 and not completed:raise
            if time.time()-last>=3:
                cur=usage()
                busy=1-(cur[1]-old[1])/max(1,cur[0]-old[0])
                old=cur
                last=time.time()
                if TITAN:
                    limit=min(38,limit+4)
                else:
                    limit=max(2,min(cap,limit+min(8,round((.961-busy)*total))))
                apply(list(pool._processes),limit if len(live)>limit and not TITAN else total)
            row=status()
            if done and len(completed)%25==0:print(time.ctime(),row)
    assert not failed and len(completed)==end-first
    write(OUT/(HOST+'.done.json'),status())
    print('complete',HOST,len(completed))
if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    collect()
