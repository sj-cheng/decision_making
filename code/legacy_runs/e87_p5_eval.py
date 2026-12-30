"""Pinned fifth-round evaluation matrix. Use the exact P4 protocol and trajectory audit."""
import os,sys,time,random,traceback
from pathlib import Path
from collections import deque,Counter
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from unittest.mock import patch
import multiprocessing as mp
import torch
import e87_p4_eval as ev
import e87_p5_policy as p5
from e87_p4_train import ROOT as P4,r,sources
from e87_r_cpu import usage,apply
from e87_r_maps import BASE

ROOT=P4.parent/'parallel5'
EV=ROOT/'eval'
SEEDS=(771,772,773)
PANELS={'development':P4/'development/verified.json','holdout':ROOT/'holdout/verified.json'}
def matrix():
    # V1, F2 and safe05 under dynamic/original settings already ran on the same dev starts.
    for a in ('F2fix','V1fix','V1mask','V1shuffle','V2','V2fix','V2mask','V2shuffle'):
        yield 'development',771,a
    for a in ('V1','A5L3'):
        yield 'holdout',771,a
    for a in ('B2-common','safe05','F2','V2','V2fix','A5F'):
        for seed in SEEDS:
            yield 'holdout',seed,a
def name(key):
    return '_'.join(map(str,key))
def policy(a,seed):
    if a=='A5L3':
        assert seed==771
        return ev.OLD
    if a=='A5F':
        if seed==771:
            ck=r.read(P4/'titan/A5F_100000.json')
            path=P4/'titan'/ck['path']
        else:
            folder=ROOT/'titan/train/A5F/A5'/str(seed)
            if not (folder/'complete.json').exists():return None
            ck=r.read(folder/'checkpoint_100000.json')
            path=folder/'checkpoint_100000.pt'
        assert ck['seed']==seed and ck['previous_steps']<100000<=ck['steps'] and ck['sha256']==r.sha(path)
        return path
    return ev.B2.parent/f'{seed}.pt'
def ranker(a,seed):
    if a.startswith('V1'):
        assert seed==771
        path=p5.V1_MODEL
    elif a.startswith('V2'):
        path=ROOT/'value/fit'/str(seed)/'model.pt'
        if not (path.parent/'verified.json').exists():return None
    else:return None
    proof=r.read(path.parent/'done.json')
    assert proof['seed']==seed and proof['status']=='complete' and proof['model_sha256']==r.sha(path)
    return path
def fixed(path,meta):
    if path.exists():assert r.read(path)==meta,path
    else:r.write(path,meta)
    return r.sha(path)
def script_versions():
    out=sources('A5F')
    for f in ['e87_p5_eval.py','e87_p4_eval.py','e87_p5_policy.py','e87_p4_safety.py','e87_p4_value.py','e87_safety.py',
              'e87_p0.py','e87_body_replay.py','e87_r_maps.py','../solvers/disc_geometry.py']:
        out[f]=r.sha(Path(f))
    return out
def tasks(key,cases,rev):
    panel,seed,a=key
    w=policy(a,seed)
    h=ranker(a,seed)
    if w is None or (a.startswith('V') and h is None):return
    folder=EV/name(key)
    folder.mkdir(exist_ok=True)
    md=r.sha(w)
    meta=dict(panel=panel,seed=seed,arm=a,weight=md,ranker=r.sha(h) if h else None,plan=rev)
    sha=fixed(folder/'manifest.json',meta)
    return [(name(key),a,c,w,md,sha,seed,h) for c in cases[panel]]
def setup(ctx,arm,w,digest):
    if arm in p5.ARMS:
        ctx.enter_context(patch.object(ev.sim,'Pursuer',p5.build(arm,ck)))
    else:original(ctx,arm,w,digest)
original=ev.setup
def one(job):
    global ck
    ck=job[-1]
    with patch.object(ev,'SEED',job[-2]),patch.object(ev,'ROOT',ROOT),patch.object(ev,'setup',setup):
        a,out=ev.run(job[:6])
    return out
def main():
    cases={k:r.read(x) for k,x in PANELS.items()}
    assert len(cases['development'])==120 and len(cases['holdout'])==200
    for group in cases.values():
        for c in group:assert r.sha(BASE/c['path'])==c['sha']
        random.Random(875002).shuffle(group)
    schedule=list(matrix())
    plan=dict(protocol='P4-disc-5Hz',radius=.3,seconds=80,files=script_versions(),
        panels={k:r.sha(x) for k,x in PANELS.items()},matrix=[list(k) for k in schedule],
        counts={name(k):len(cases[k[0]]) for k in schedule},prior_cross=410)
    rev=fixed(EV/'plan.json',plan)
    remaining=list(schedule)
    jobs={}
    scores={name(k):Counter() for k in schedule}
    total=sum(plan['counts'].values())
    live={}
    done=set()
    errors=[]
    tries=Counter()
    start=last=scan=time.time()
    previous=usage()
    cap=min(106,len(os.sched_getaffinity(0)))
    limit=4
    def status():
        d=dict(time=time.time(),start=start,total=total,live=len(live),limit=limit,completed=sum(s['games'] for s in scores.values()),
            pending_models=[name(k) for k in remaining],errors=errors,retries=sum(tries.values()),done=sorted(done),
            running={g:len(q) for g,q in jobs.items() if g not in done},scores=scores)
        r.write(EV/'progress.json',d)
    def scan_tasks():
        for key in remaining.copy():
            q=tasks(key,cases,rev)
            if q:
                jobs[name(key)]=deque(q)
                remaining.remove(key)
                print(time.ctime(),'unlocked',name(key),len(q))
    scan_tasks()
    status()
    rounds=Counter()
    with ProcessPoolExecutor(cap,mp_context=mp.get_context('fork')) as pool:
        while len(done)<len(schedule):
            t=time.time()
            if remaining and t-scan>=12:
                scan_tasks()
                scan=t
            if t-last>=3:
                cur=usage()
                busy=1-(cur[1]-previous[1])/max(1,cur[0]-previous[0])
                previous=cur
                last=t
                cross=r.read(EV/'cross/progress.json')
                if not (EV/'cross/scores.json').exists() and cross['live']>46:
                    limit=4
                elif not (ROOT/'value/main.done.json').exists():
                    # Collection adjusts independently using measured whole-host CPU.
                    limit=min(30,limit+4)
                else:
                    limit=max(2,min(cap,limit+min(8,round((.961-busy)*len(os.sched_getaffinity(0))))))
                apply(list(pool._processes),limit if len(live)>limit else len(os.sched_getaffinity(0)))
            while len(live)<limit:
                avail=[g for g,q in jobs.items() if q]
                if not avail:break
                g=min(avail,key=lambda tag:(not tag.startswith('development'),rounds[tag]))
                job=jobs[g].popleft()
                rounds[g]+=1
                live[pool.submit(one,job)]=job
            status()
            if not live:
                if errors:raise RuntimeError(errors)
                time.sleep(8)
                continue
            ready,_=wait(live,timeout=2,return_when=FIRST_COMPLETED)
            for f in ready:
                job=live.pop(f)
                g=job[0]
                try:result=f.result()
                except Exception:
                    traceback.print_exc()
                    k=g+'/'+job[2]['case']
                    tries[k]+=1
                    if tries[k]<3:jobs[g].append(job)
                    else:errors.append(k)
                    if len(errors)>=5:raise
                    continue
                scores[g].update(result)
                if scores[g]['games']==plan['counts'][g]:
                    r.write(EV/g/'scores.json',{job[1]:scores[g]})
                    done.add(g)
                    print(time.ctime(),'complete',g,scores[g])
    assert not errors
    status()
    r.write(EV/'scores.json',scores)
    print(time.ctime(),'all complete',total)
if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    main()
