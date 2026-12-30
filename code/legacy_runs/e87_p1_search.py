"""P1 ablation. Clip the no-target search rays to the known planning domain."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import fcntl
import multiprocessing as mp
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch

from e87_follow import ROOT, SCREEN, SRC, P1, b2, sim, evaluate_case, PROTOCOL, load_run, read, sha
from e87_follow_report import measure, report
from e87_p1.planar.bridge import command, visible_target

OUT=ROOT/'search'
BASES=('Pierson-local','DACOOP-A-local')


def bounded_direction(view):
    """Cap free-range by distance to the planner's ±9 m box. Break ties by heading."""
    rays=np.column_stack((np.cos(view.scan_angles),np.sin(view.scan_angles)))
    slack=np.maximum(0.,9.-np.sign(rays)*view.position)
    limits=np.divide(slack,np.abs(rays),out=np.full_like(rays,np.inf),where=np.abs(rays)>1e-12)
    ranges=np.minimum(view.scan_ranges,limits.min(axis=1))
    indices=np.flatnonzero(ranges>=ranges.max()-1e-9)
    heading=np.array([np.cos(view.heading),np.sin(view.heading)])
    return rays[indices[np.argmax(rays[indices]@heading)]]


class Search:
    def __init__(self,arm,policy):
        self.arm=arm
        self.policy=policy

    def propose(self,view):
        if self.arm=='Pierson-local':
            seen=any(t.id not in view.captured and 0<=view.time-t.time<=1.25 for t in view.targets)
        elif self.arm=='DACOOP-A-local':
            seen=visible_target(view) is not None
        else:
            raise ValueError(self.arm)
        if seen:
            return self.policy.propose(view)
        return command(view,1.125*bounded_direction(view))


def build(arm):
    method=P1[arm]()
    return replace(method,name=arm+'-bounded',revision=method.revision+'+'+sha(Path(__file__)),
                   factory=lambda i,s:Search(arm,method.factory(i,s)))


def evaluate(arm,key):
    method=build(arm)
    path=OUT/PROTOCOL/method.name/key
    if path.exists():
        s=load_run(path)['summary']
    else:
        s=evaluate_case(method,key[4:],771,OUT)
    assert s['arm']==method.name and s['revision']==method.revision
    assert key=='771_'+s['case'] and s['checkpoint_sha256']==method.weights
    return arm


def wait_panel(batch):
    path=ROOT/batch/'progress.json'
    while True:
        p=read(path)
        if p['failed'] or time.time()-p['time']>900 and p['completed']!=p['total']:
            raise RuntimeError('check '+batch)
        if p['completed']==p['total']:
            return
        time.sleep(15)


def run(workers):
    primary=read(ROOT/'P1/manifest.json')
    keys=[k for k in read(SCREEN/'manifest.json')['keys'] if k.startswith('771_')]
    assert len(keys)==40 and set(keys)<=set(primary['keys'])
    files={k:sha(SRC/k) for k in primary['hashes']}
    assert files==primary['hashes']
    for name in ('e87_p1_search.py','e87_p1/planar/bridge.py'):
        files[name]=sha(SRC/name)
    for case in sim.development_cases():
        assert sha(Path(case['path']))==primary['worlds'][case['case']]
    for a in BASES:
        assert build(a).weights==primary['weights'][a]
    manifest=dict(keys=keys,hashes=files,arms=[build(a).name for a in BASES],
                  control=sha(ROOT/'P1/manifest.json'))
    stamp=OUT/'manifest.json'
    if stamp.exists():
        assert read(stamp)==manifest
    else:
        b2.write(stamp,manifest)
    jobs=[(a,k) for k in keys for a in BASES]
    done=Counter()
    def progress(phase,failed=None):
        info=dict(time=time.time(),phase=phase,completed=sum(done.values()),total=len(jobs),
                  per_arm=done,workers=workers,failed=failed or [])
        b2.write(OUT/'progress.json',info)
        print(time.ctime(),info,flush=True)
    progress('queued_after_P0')
    wait_panel('P0')
    progress('evaluate')
    with patch.object(b2.lidar,'raycast_lidar',b2.fast_scan), \
            ProcessPoolExecutor(workers,mp_context=mp.get_context('fork')) as pool:
        pending={pool.submit(evaluate,*job):job for job in jobs}
        for f in as_completed(pending):
            try:
                done[f.result()]+=1
            except Exception:
                progress('failed',[pending[f]])
                raise
            progress('evaluate')
    progress('wait_P1_pairs')
    wait_panel('P1')
    rows={}
    contrasts=[]
    for arm in ('B2-common',*BASES):
        digest=primary['models']['771'] if arm=='B2-common' else primary['weights'][arm]
        rows[arm]=[measure(ROOT/'P1'/PROTOCOL/arm/k,arm,k,PROTOCOL,digest) for k in keys]
        if arm!='B2-common':
            new=build(arm).name
            rows[new]=[measure(OUT/PROTOCOL/new/k,new,k,PROTOCOL,digest) for k in keys]
            contrasts.append((new,arm))
    report(OUT,'P1 搜索方向对照',rows,contrasts,
           '沿用 P0 初筛的 40 个开发起点，每种方法每起点一次。bounded 只改变无目标时的搜索。'
           '把射线长度截到已知规划域边界，并列时选与航向最接近者。保留相同的追击、记忆时长与执行器。'
           '这是根据首轮诊断提出的探索性对照，不能用于独立检验。',40)
    progress('complete')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=16)
    args=ap.parse_args()
    assert 1<=args.workers<=34
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args.workers)
