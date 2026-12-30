"""P08 training-only collection. P05 counterfactual labels, P07 transport, P08 visitor."""
from pathlib import Path
from collections import deque,Counter
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from unittest.mock import patch
import os,time,traceback,random
import numpy as np
import torch
import e87_p5_branches as b
import e87_r_teacher as teacher
from e87_p5_policy import _load_v2
from e87_r_cpu import usage,apply
from e87_r_maps import sha,read,write
import comm_runtime as link

ROOT=Path(__file__).resolve().parents[1]
HOST='titan' if str(ROOT).startswith('/data1/') else 'main'
OUT=ROOT/'mixed'/HOST
DATA=ROOT/'inputs'
LINKS=('ref5','delay300','delay500','loss30','mixed','outage')
N=1200
CUT=720
Visitor=b.World
original_label=b.label
NET=None
CHANNEL=None

def score(x):
    z=x.clone()
    z[:,31]=torch.where(x[:,30]>0,.2,0.)
    return NET(z)

class World(Visitor):
    def __init__(self,case,behavior):
        with link.installed(b.s,case,CHANNEL):
            super().__init__(case,behavior)

def label(w,i,choices,horizon):
    msg=w.obs[i].peer_messages
    age=w.obs[i].timestamp-msg[-1].timestamp if msg else 0.
    for c in choices:
        assert bool(c.features[30])==bool(msg) and abs(c.features[31]-age)<1.e-6
    if w.t:
        expected=w.link.read_ages[2*(w.t-1)+i]
        assert (expected is not None)==bool(msg)
        if msg:assert abs(expected/10-age)<1.e-6
    return original_label(w,i,choices,horizon)

def task(k):
    global CHANNEL
    CHANNEL=LINKS[(k//2)%len(LINKS)]
    visitor=('F2','V2_age')[k%2]
    dst=OUT/'parts'/f'{k:04}.npz'
    if not dst.exists():
        random.seed(870800+k)
        np.random.seed(870800+k)
        # P05 calls its learned visitor V1 internally. Only the P08 ranker is loaded here.
        with patch.object(b,'World',World),patch.object(b,'label',label):
            d=b.sample(k)
        assert (d['behavior']==('F2','V1')[k%2]).all()
        d['behavior']=np.full(b.COUNT,visitor)
        d['v2_age_index']=d.pop('v1_index')
        d['channel']=np.full(b.COUNT,CHANNEL)
        d['host']=np.full(b.COUNT,HOST)
        d['shard']=np.full(b.COUNT,k)
        d['revision']=np.full(b.COUNT,sha(OUT/'manifest.json'))
        tmp=dst.with_suffix('.tmp')
        with tmp.open('wb') as f:np.savez_compressed(f,**d)
        tmp.replace(dst)
    with np.load(dst,allow_pickle=False) as d:
        mask=d['valid']
        assert d['x'].shape==(10,4,len(b.FEATURE_NAMES)) and mask.sum(1).min()>=2
        assert all(np.isfinite(d[k]).all() for k in ('x','outcomes','y'))
        assert (d['cycle']+d['horizon']<=80).all()
        assert (d['behavior']==visitor).all() and (d['channel']==CHANNEL).all()
        assert (d['revision']==sha(OUT/'manifest.json')).all()
        assert set(d['case'])<={b.schedule[idx]['case'] for idx in b.order[k::N]}
        x=d['x'][:,0]
        return int(mask.sum()),int((x[:,30]==0).sum()),int((x[:,31]>.201).sum())

def main():
    global NET
    assert __debug__
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    (OUT/'parts').mkdir(exist_ok=True,parents=True)
    teacher.BASE=ROOT.parents[4]
    teacher.OUT=OUT
    b.schedule=read(DATA/'schedule.json')
    assert len(b.schedule)==50050 and len({x['case'] for x in b.schedule})==50050
    assert not {x['map_hash'] for x in b.schedule[50:]}&{x['map_hash'] for x in b.schedule[:50]+read(DATA/'panel.json')}
    files=read(DATA/'parent.json')['files']
    for f,h in files.items():
        if f.startswith(('snapshot/code/','snapshot/experiments/E087/P07/')) or f in ('inputs/V2.pt','inputs/B2.pt','inputs/schedule.json','inputs/panel.json'):
            assert sha(ROOT/f)==h,f
    assert sha(b.s.BODY/'models/771.pt')==sha(DATA/'B2.pt')
    NET=_load_v2(DATA/'V2.pt')
    b.ranker=score
    b.N=N
    b.SAMPLE_SEED=8708800
    b.order=np.random.default_rng(8708771).permutation(np.arange(50,50050))
    lo,hi=(0,CUT) if HOST=='main' else (CUT,N)
    manifest=dict(host=HOST,start=lo,end=hi,shards=N,count=b.COUNT,links=list(LINKS),visitors=['F2','V2_age'],
                  features=list(b.FEATURE_NAMES),revision=sha(Path(__file__)),launcher=sha(Path(__file__).with_suffix('.sh')),
                  parent=sha(DATA/'parent.json'),order=8708771,sample=b.SAMPLE_SEED,ranker=sha(DATA/'V2.pt'))
    file=OUT/'manifest.json'
    if file.exists():assert read(file)==manifest
    else:write(file,manifest)
    print(time.ctime(),'verified',HOST,lo,hi,flush=True)
    jobs=deque(range(lo,hi))
    live={}
    attempts=Counter()
    cpus=len(os.sched_getaffinity(0))
    cap=min(cpus,80 if HOST=='main' else 56)
    target=.95 if HOST=='main' else 1.
    limit=30 if HOST=='main' else 32
    done=branches=missing=stale=0
    start=last=time.time()
    prev=usage()
    busy=0.
    def status(state):
        d=dict(state=state,host=HOST,time=time.time(),start=start,completed=done,total=hi-lo,decisions=done*10,
               branches=branches,missing=missing,older_than_200ms=stale,limit=limit,live=len(live),
               busy=busy,target=target,retries=sum(attempts.values()),manifest=sha(file))
        write(OUT/'progress.json',d)
    with ProcessPoolExecutor(cap) as pool:
        status('running')
        while jobs or live:
            if time.time()-last>=3:
                cur=usage()
                busy=1-(cur[1]-prev[1])/max(1,cur[0]-prev[0])
                last=time.time()
                prev=cur
                if HOST=='main':
                    limit=max(1,min(cap,limit+max(-12,min(8,round((target-busy)*cpus)))))
                    if read(ROOT/'meta/curve-progress.json')['state']=='running':limit=min(limit,3)
                else:
                    limit=min(cap,limit+min(5,round((target-busy)*cpus)))
                    limit=min(limit,36 if not (ROOT/'meta/collection-A1C-A2C.json').exists() or read(ROOT/'meta/collection-A1C-A2C.json')['live']>=48 else cap)
                apply(list(pool._processes),limit if len(live)>limit else cpus)
                status('running')
            while jobs and len(live)<limit:
                k=jobs.popleft()
                live[pool.submit(task,k)]=k
            ready,_=wait(live,timeout=1.,return_when=FIRST_COMPLETED)
            for f in ready:
                k=live.pop(f)
                try:
                    count,a,z=f.result()
                except Exception:
                    traceback.print_exc()
                    attempts[k]+=1
                    if attempts[k]>1 or (not done and sum(attempts.values())>=4):
                        status('failed')
                        for x in live:x.cancel()
                        raise
                    jobs.appendleft(k)
                    continue
                branches+=count
                missing+=a
                stale+=z
                done+=1
                if done==1 or done%25==0:print(time.ctime(),done,branches,flush=True)
    assert done==hi-lo
    status('complete')
if __name__=='__main__':main()
