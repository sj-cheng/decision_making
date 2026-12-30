"""E87 third panel. Screen on development starts, protect host throughput and retain replay audits."""
from collections import Counter,deque
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from functools import partial
from pathlib import Path
from unittest.mock import patch
import contextlib,os,sys,time,tempfile,random,math,traceback,multiprocessing as mp
import numpy as np
import torch
from e87_p0_batch import sim,b2,OUT as SCREEN,P0Car,panel,sha,read
from e87_body_replay import load_run
from e87_follow_report import measure,report
from e87_r_cpu import usage,apply
from e87_r_maps import write

OUT=sim.BODY/'parallel3'
BASE=b2.OUT/'episodes'
PROTO='E87-S-v1'

def run_one(a,k):
    seed,c=CASES[k]
    dest=OUT/'runs'/a/k
    if a=='safe05':
        car=partial(P0Car,arm=a)
    else:
        from e87_safety import SafetyCar
        car=partial(SafetyCar,arm=a)
    with patch.object(sim,'Pursuer',car):
        s,logs,arrays=sim.play(c,seed,80)
    s.update(protocol=PROTO,arm=a,layout=c['layout'],code=STAMP)
    assert s['cycles']==80 or len(s['events'])==2
    assert s['link']['packets']==10*s['cycles'] and s['checkpoint_sha256']==MODELS[str(seed)]
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        path=Path(tmp)/'episode'
        path.mkdir()
        np.savez_compressed(path/'motion.npz',**arrays)
        write(path/'run.json',dict(summary=s,logs=logs))
        with open(os.devnull,'w') as f,contextlib.redirect_stdout(f):
            load_run(path)
        path.rename(dest)
    return s['cycles']

def process(group,arms,keys):
    root=OUT/group
    root.mkdir(exist_ok=True)
    for a in arms: (OUT/'runs'/a).mkdir(parents=True,exist_ok=True)
    tasks=[(a,k) for k in keys for a in arms]
    random.Random(870901).shuffle(tasks)
    q=deque()
    done=Counter()
    fail={}
    for a,k in tasks:
        p=OUT/'runs'/a/k
        if p.exists():
            s=read(p/'run.json')['summary']
            assert s['code']==STAMP and s['arm']==a
            done[a]+=1
        else: q.append((a,k))
    start=time.time()
    n=len(os.sched_getaffinity(0))
    cap=min(n-4,94)
    limit=min(cap,54)
    load=None
    pending={}
    def status(phase):
        info=dict(start=start,time=time.time(),phase=phase,total=len(tasks),done=sum(done.values()),by_arm=done,
            active=len(pending),limit=limit,cpu=load,failed=list(fail))
        write(root/'progress.json',info)
        print(time.ctime(),info)
    status('running')
    with sim.enable('cpu'),patch.object(b2.lidar,'raycast_lidar',b2.fast_scan),ProcessPoolExecutor(cap,mp_context=mp.get_context('fork')) as pool:
        prev=usage()
        last=time.time()
        while pending or q:
            while q and len(pending)<limit:
                job=q.popleft()
                pending[pool.submit(run_one,*job)]=job
            finished,_=wait(pending,timeout=2,return_when=FIRST_COMPLETED)
            for f in finished:
                a,k=pending.pop(f)
                try:
                    f.result()
                    done[a]+=1
                except Exception:
                    fail[a+'_'+k]=traceback.format_exc()
                    write(root/'errors.json',fail)
                    print(fail[a+'_'+k])
                    if len(fail)>=4: q.clear()
            if time.time()-last>3:
                cur=usage()
                load=round(100*(1-(cur[1]-prev[1])/(cur[0]-prev[0])),2)
                if load>97.5:limit=max(2,limit-math.ceil((load-96)*n/100))
                elif load<95:limit=min(cap,limit+min(4,max(1,round((96-load)*n/100))))
                ids=list(pool._processes)
                if len(pending)>limit:
                    osmask=set(sorted(os.sched_getaffinity(0))[:limit])
                    for i in ids:
                        try: os.sched_setaffinity(i,osmask)
                        except ProcessLookupError:pass
                else: apply(ids,n)
                last=time.time()
                prev=cur
                status('running')
    status('failed' if fail else 'reporting')
    if fail:raise RuntimeError('missing results')
    def table(folder,keys,add_old=False):
        rows={}
        for a in ['B2',*arms]:
            rows[a]=[]
            for k in keys:
                p=BASE/k if a=='B2' else OUT/'runs'/a/k
                proto='B2-disc-0.30-v2' if a=='B2' else PROTO
                if add_old and k in INITIAL and a!='B2':
                    assert a=='safe05'
                    p=SCREEN/'episodes'/a/k
                    proto='P0-screen-v1'
                rows[a].append(measure(p,a,k,proto,MODELS[str(CASES[k][0])]))
        report(folder,group,rows,[(a,'B2') for a in arms],
            '同一原 A4 模型，5 Hz 基础通信。全程统一局部规划，保留仿真器全局保护。开发集配对结果。',len(keys))
    table(root,keys)
    if arms==['safe05']: table(root/'combined',sorted(CASES),True)
    status('complete')

if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    CASES={f"{s}_{c['case']}":(s,c) for s,c in b2.schedule()}
    INITIAL=panel()
    old=read(SCREEN/'manifest.json')
    MODELS=old['models']
    assert set(INITIAL)==set(old['keys']) and len(CASES)==600
    assert all(sim.actor(i)[1]==MODELS[str(i)] for i in b2.SEEDS)
    assert all(sha(Path(k) if k!='disc_geometry.py' else Path('../solvers')/k)==v for k,v in old['hashes'].items())
    group=sys.argv[1]
    files=['e87_s_batch.py','e87_p0.py','e87_body.py','e87_body_motion.py']
    if group!='expand05': files+=['e87_safety.py']
    root=OUT/group
    root.mkdir(exist_ok=True)
    stamp=root/'config.json'
    cfg={k:sha(Path(k)) for k in files}
    if stamp.exists(): assert read(stamp)==cfg
    else:write(stamp,cfg)
    STAMP=sha(stamp)
    if group=='expand05':
        process(group,['safe05'],sorted(set(CASES)-set(INITIAL)))
    elif group=='safety':
        process(group,['S2','S3','S4','S5','S6','S7','S8','S9'],sorted(INITIAL))
    else:raise ValueError(group)
