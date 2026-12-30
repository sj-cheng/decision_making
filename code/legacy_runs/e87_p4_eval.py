"""E87 P4 paired evaluations. Per-game publication follows 100 Hz verification."""
from pathlib import Path
import os, sys, time, json, tempfile, hashlib, random, traceback
from contextlib import ExitStack
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import multiprocessing as mp
from collections import Counter, deque
from functools import partial,lru_cache
from unittest.mock import patch
import torch
import numpy as np
from e87_p4_train import ROOT, r, policy, sources, SEED
import e87_p3_speed as speed
import e87_safety as safety
import e87_p0 as p0
from e87_r_cpu import usage, apply
from e87_body_replay import load_run

sim=r.sim
GROUPS={'fair':['B2-common','B2','safe05','S9','B2-safe','A5-safe','B2-menu','B2-goal'],
        'tree':['A5L1','A5L2','A5L3'],'dev':['B2','safe05','S9','F0','F1','F2']}
OLD=r.ROOT/'A5/771/policy_00128.pt'
B2=sim.BODY/'models/771.pt'

@lru_cache(maxsize=4)
def network(name,weight):
    ck=torch.load(weight,map_location='cpu',weights_only=True)
    assert ck['seed']==SEED and ck['arm']==name[:2]
    net=r.networks(name[:2])[0]
    net.load_state_dict(ck['actor'])
    return net.eval()

def shared(car,arm):
    class Modified(car):
        def propose(self,obs,detections):
            original=sim.local_proposal
            def choose(start,preferred,speed,goal,boxes,near,backups=()):
                if arm.endswith('-safe'):
                    return p0.safe_local(start,preferred,speed,preferred.endpoint,
                                p0.measured_edges(obs),near,(),.05)
                if arm=='B2-goal':backups=()
                if arm=='B2-menu':goal=preferred.endpoint
                return original(start,preferred,speed,goal,boxes,near,backups)
            with patch.object(sim,'local_proposal',choose):
                return super().propose(obs,detections)
    return Modified

def setup(ctx,arm,weight,ckhash):
    car=sim.Pursuer
    if arm=='safe05':car=partial(p0.P0Car,arm=arm)
    elif arm=='S9':car=partial(safety.SafetyCar,arm=arm)
    elif arm.startswith('F'):
        from e87_p4_safety import SafetyCar
        car=partial(SafetyCar,arm=arm)
    elif arm.startswith('A'):
        net=network(arm,weight)
        def factory(i,s):
            if arm=='A5-safe':return r.Policy('A5',net,s*1000+i,0.)
            return policy(arm,net,s*1000+i,-1.)
        car=r._cars(sim,r.Method(arm,'p4',factory,ckhash),SEED)
        ctx.enter_context(patch.object(sim,'actor',lambda seed:(None,ckhash)))
    elif arm in ('B2-common','B2-safe'):
        car=r._cars(sim,r.Method('B2-common','p4',None),SEED)
    elif arm not in ('B2','B2-menu','B2-goal'):raise ValueError(arm)
    if arm.endswith(('-safe','-menu','-goal')):car=shared(car,arm)
    ctx.enter_context(patch.object(sim,'Pursuer',car))

def run(job):
    group,arm,c,weight,digest,revision=job
    case=r.resolve(c)
    dst=ROOT/'eval'/group/arm/c['case']
    dst.parent.mkdir(parents=True,exist_ok=True)
    if not dst.exists():
        with ExitStack() as ctx:
            setup(ctx,arm,weight,digest)
            ctx.enter_context(speed.fast())
            s,logs,arrays=sim.play(case,SEED,80)
        s.update(arm=arm,group=group,revision=revision,world_sha256=c['sha'],protocol='P4-disc-5Hz')
        with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
            p=Path(tmp)/'episode'
            p.mkdir()
            np.savez_compressed(p/'motion.npz',**arrays)
            r.write(p/'run.json',dict(summary=s,logs=logs))
            load_run(p)
            p.rename(dst)
    else:s=load_run(dst)['summary']
    assert s['revision']==revision and s['arm']==arm and s['group']==group and s['world_sha256']==c['sha']
    assert s['seed']==SEED and s['case_seed']==c['seed'] and s['map_hash']==c['map_hash'] and s['checkpoint_sha256']==digest
    assert s['link']['bytes_sent']==710*s['cycles'] and s['radius']==.30
    n=len(s['events'])
    assert n==2 or s['cycles']==80
    veto=sum(s['vetoes'].get(p,0) for p in ('P0','P1'))
    return arm,dict(games=1,first=int(n>=1),double=int(n==2),clean=int(n==2 and not veto),veto=veto,cycles=s['cycles'])

def jobs(group,checkpoint=None):
    dev=group=='dev'
    panel=ROOT/'development/verified.json' if dev else r.PREV/'schedule.json'
    cases=r.read(panel)[:120 if dev else 50]
    arms=GROUPS[group] if not checkpoint else [group.split('_')[0]]
    files=['e87_p4_eval.py','e87_p0.py','e87_safety.py','e87_body_replay.py','e87_p4_train.py',
        'e87_ext_roll.py','e87_p1/evaluation.py','e87_body.py','e87_body_motion.py','e87_link.py','e87_p3_speed.py',
        'e87_r_teacher.py','e87_body_batch.py','e86_accel.py','e85_eval.py','e83_runtime.py','e87_ntelocal.py']
    if dev:files.append('e87_p4_safety.py')
    deps={f:r.sha(Path(f)) for f in files}
    if group=='tree' or checkpoint:deps.update(sources(arms[0]))
    weights={a:Path(checkpoint) if checkpoint else OLD if a.startswith('A') else B2 for a in arms}
    digests={a:r.sha(p) for a,p in weights.items()}
    folder=ROOT/'eval'/group
    folder.mkdir(parents=True,exist_ok=True)
    meta=dict(group=group,seed=SEED,weights=digests,files=deps,panel=r.sha(panel),cases=len(cases),horizon=80)
    manifest=folder/'manifest.json'
    if manifest.exists():assert r.read(manifest)==meta
    else:r.write(manifest,meta)
    rev=r.sha(manifest)
    random.Random(870444).shuffle(cases)
    return [(group,a,c,weights[a],digests[a],rev) for c in cases for a in arms]

def batch(group,cap,checkpoint=None):
    tasks=jobs(group,checkpoint)
    folder=ROOT/'eval'/group
    q=deque(tasks)
    active={}
    failures=[]
    scores={j[1]:Counter() for j in tasks}
    start=last=time.time()
    before=usage()
    n=len(os.sched_getaffinity(0))
    limit=min(cap,24)
    def status():
        r.write(folder/'progress.json',dict(time=time.time(),start=start,total=len(tasks),live=len(active),
              completed=sum(c['games'] for c in scores.values()),limit=limit,failures=failures,scores=scores))
    status()
    with ProcessPoolExecutor(cap,mp_context=mp.get_context('fork')) as pool:
        while q or active:
            while q and len(active)<limit:
                job=q.popleft()
                active[pool.submit(run,job)]=job
            done,_=wait(active,timeout=2,return_when=FIRST_COMPLETED)
            for f in done:
                j=active.pop(f)
                try:
                    a,out=f.result()
                    scores[a].update(out)
                except Exception:
                    traceback.print_exc()
                    failures.append([j[1],j[2]['case']])
                    if len(failures)>10:raise
            if time.time()-last>=3:
                now=usage()
                busy=1-(now[1]-before[1])/max(1,now[0]-before[0])
                before=now
                last=time.time()
                limit=max(2,min(cap,limit+min(6,round((.962-busy)*n))))
                apply(list(pool._processes),limit if len(active)>limit else n)
            status()
    assert not failures
    r.write(folder/'scores.json',scores)
    print('complete',group,scores)
if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    batch(sys.argv[1],int(sys.argv[2]),*sys.argv[3:])
