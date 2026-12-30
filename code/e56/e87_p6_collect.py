"""E87 P6 CPU workers. The coordinator assigns each (margin, shard) exactly once."""
import os,sys,time,traceback
from collections import Counter,deque
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import multiprocessing as mp
from pathlib import Path
import numpy as np
import torch
from e87_r_maps import OUT as TRAIN,HOST,TITAN,read,sha,write
from e87_r_cpu import usage,apply
from e87_p4_safety import FEATURE_NAMES

ROOT=TRAIN.parent/'parallel6'
OUT=ROOT/'value'
P5=ROOT.parent/'parallel5'
N=2000
COUNT=10
MODES=('fixed','dynamic')
PREVIEW=200
def tag(m,k):return f'{m}_{k:04d}'
def order():
    # Give both arms an early training preview. Release the fixed models first.
    return [tag(m,k) for k in range(PREVIEW) for m in MODES]+[tag(m,k) for m in MODES for k in range(PREVIEW,N)]
def manifest():
    files=['e87_p6.sh','e87_p6_collect.py','e87_p6_branches.py','e87_p5_policy.py',
           'e87_p5_branches.py','e87_p4_branches.py','e87_p4_value.py','e87_p4_safety.py','e87_p4_train.py',
           'e87_ext_roll.py','e87_p3_speed.py','e87_body.py','e87_body_motion.py','e87_link.py','e87_p0.py',
           'e87_r_teacher.py','e87_body_batch.py','e87_r_maps.py','e86_accel.py','../solvers/disc_geometry.py']
    ck=P5/'value/fit/771'
    assert read(ck/'done.json')['model_sha256']==sha(ck/'model.pt')
    return dict(n=N,count=COUNT,preview=PREVIEW,arms=list(MODES),features=list(FEATURE_NAMES),
        schedule=sha(TRAIN/'schedule.json'),dev=sha(ROOT.parent/'parallel4/development/verified.json'),
        v2=sha(ck/'model.pt'),policy=sha(ROOT.parent/'models/771.pt'),files={f:sha(Path(f)) for f in files})
def frozen(path,v):
    if path.exists():assert read(path)==v,path
    else:write(path,v)
    return sha(path)
def check(data,mode):
    valid=data['valid']
    assert data['x'].shape==(COUNT,4,len(FEATURE_NAMES)) and valid.shape==(COUNT,4)
    assert valid.dtype==np.bool_ and valid.sum(1).min()>=2
    assert (data['behavior']==('V2fix' if mode=='fixed' else 'V2')).all()
    assert (data['horizon']>3).sum()==6
    assert np.isfinite(data['x'][valid]).all()
    assert (data['cycle']+data['horizon']<=80).all()
    assert np.isin(data['horizon'],[3,5,6,7,8]).all()
    assert len(set(zip(data['case'],data['cycle'],data['ego'])))==COUNT
    for suffix in ('','3'):
        out=data['outcomes'+suffix][valid]
        team=data['team'+suffix][valid]
        assert np.isfinite(out).all() and np.isfinite(team).all()
        np.testing.assert_allclose(data['y'+suffix][valid],out@np.array([5,-.5,.2],np.float32),rtol=1e-5,atol=3e-6)
    return int(valid.sum())
current=None
def collect(name):
    global current
    mode,s=name.split('_')
    dst=OUT/'parts'/(name+'.npz')
    if dst.exists():
        with np.load(dst,allow_pickle=False) as d:
            assert str(d['origin'])==HOST and str(d['task'])==name and str(d['revision'])==revision
            return check(dict(d),mode)
    if current!=mode:
        branches.setup_jobs(mode)
        current=mode
    data=branches.sample(int(s))
    size=check(data,mode)
    tmp=dst.with_suffix(f'.{os.getpid()}.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,origin=HOST,task=name,revision=revision,**data)
    tmp.replace(dst)
    return size
def run():
    global current,branches,revision
    import e87_p6_branches as branches
    (OUT/'parts').mkdir(parents=True,exist_ok=True)
    revision=frozen(OUT/'manifest.json',manifest())
    branches.setup_jobs('fixed')
    current='fixed'
    queue=OUT/(HOST+'.queue.json')
    print(time.ctime(),'ready',HOST,revision)
    total=len(os.sched_getaffinity(0))
    cap=total if TITAN else min(108,total)
    limit=min(cap,56 if TITAN else 35)
    prev=usage()
    start=last=time.time()
    assigned=[]; pending=deque(); live={}; complete={}; attempts=Counter(); failures=[]
    final=False; busy=0.
    def status():
        row=dict(host=HOST,start=start,time=time.time(),assigned=len(assigned),final=final,
                 shards=len(complete),states=len(complete)*COUNT,branches=sum(complete.values()),
                 live=len(live),limit=limit,busy=round(busy,4),failures=failures,retries=sum(attempts.values()),
                 manifest=revision,remaining=len(pending),completed_by_mode=dict(Counter(t.split('_')[0] for t in complete)))
        write(OUT/(HOST+'.json'),row)
        return row
    with ProcessPoolExecutor(cap,mp_context=mp.get_context('fork')) as pool:
        while True:
            if not final and queue.exists():
                q=read(queue)
                assert q['manifest']==revision and q['host']==HOST
                assert q['jobs'][:len(assigned)]==assigned
                pending.extend(q['jobs'][len(assigned):])
                assigned=q['jobs']
                final=q['final']
            while pending and len(live)<limit:
                task=pending.popleft()
                live[pool.submit(collect,task)]=task
            if final and not (pending or live):break
            if live:results,_=wait(live,timeout=2,return_when=FIRST_COMPLETED)
            else:results=[];time.sleep(2)
            for f in results:
                task=live.pop(f)
                try:complete[task]=f.result()
                except Exception:
                    attempts[task]+=1
                    traceback.print_exc()
                    if attempts[task]<=2:pending.append(task)
                    else:failures.append(task)
                    if len(failures)>=3 or (len(attempts)>6 and not complete):
                        status()
                        raise
            if time.time()-last>=3:
                cur=usage()
                busy=1-(cur[1]-prev[1])/max(1,cur[0]-prev[0])
                prev=cur;last=time.time()
                if not TITAN:
                    limit=max(2,min(cap,limit+min(8,round((.965-busy)*total))))
                    apply(list(pool._processes),limit if len(live)>limit else total)
            row=status()
            if results and len(complete)%20==0:print(time.ctime(),row)
    assert set(assigned)==complete.keys() and not failures
    write(OUT/(HOST+'.done.json'),status())
    print(time.ctime(),'completed',HOST,len(complete))
if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if sys.argv[1:]==['--manifest']:print(frozen(OUT/'manifest.json',manifest()))
    else:run()
