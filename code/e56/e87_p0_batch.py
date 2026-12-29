"""Stratified P0 screening. Spawn one independent simulator per worker process."""
import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import fcntl
from functools import partial
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import tempfile
import time
import traceback
from unittest.mock import patch

import numpy as np
import torch
import e87_body_batch as b2
from e87_p0 import ARMS, P0Car, sim

OUT = sim.BODY/'P0_screen_v1'
SEED = 870201


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def panel():
    randomizer = random.Random(SEED)
    cases = sim.development_cases()
    chosen = []
    for layout in sorted({c['layout'] for c in cases}):
        block = sorted((c for c in cases if c['layout']==layout), key=lambda c:c['case'])
        assert len(block)==10
        chosen.extend(randomizer.sample(block, 2))
    samples = {str(s)+'_'+c['case']:(s,c) for c in chosen for s in b2.SEEDS}
    assert len(samples)==120
    return samples


def prepare(samples):
    src = Path(__file__).resolve().parent
    files = [src/name for name in ('e87_body.py','e87_body_motion.py','e87_body_batch.py',
             'e87_p0.py','e87_p0_batch.py','../solvers/disc_geometry.py','e86_accel.py','e87_link.py')]
    hashes = {p.name:sha(p) for p in files}
    old = read(b2.OUT/'manifest.json')
    assert all(old['sha256'][k]==v for k,v in hashes.items() if k in old['sha256'])
    assert read(b2.OUT/'audit.json')['verified']==600
    for seed in b2.SEEDS:
        assert sim.actor(seed)[1]==old['models'][str(seed)]
    for key,(s,c) in samples.items():
        row = read(b2.OUT/'episodes'/key/'run.json')['summary']
        assert (row['case_seed'],row['map_hash'],row['checkpoint_sha256'],row['requested_cycles']) == (
            c['seed'],c['map_hash'],old['models'][str(s)],80)
    # Compare accelerated raycasting with the reference at every selected start.
    for c in {c['case']:c for s,c in samples.values()}.values():
        boxes,state,_ = sim.load_world(c)
        p = state[4:6,0].copy()
        np.testing.assert_array_equal(b2.lidar.raycast_lidar(p, boxes), b2.fast_scan(
            p,boxes,num_rays=256,max_range=10.,angle_offset=0.,noise_std=0.,rng=None))
    manifest = dict(keys=sorted(samples), arms=list(ARMS), seed=SEED, cycles=80, models=old['models'],
                    hashes=hashes, worlds={c['case']:sha(Path(c['path'])) for s,c in samples.values()})
    stamp = OUT/'manifest.json'
    if stamp.exists():
        assert read(stamp)==manifest, 'do not mix versions'
    else:
        b2.write(stamp, manifest)


def episode(arm,key,seed,case):
    start = time.monotonic()
    with patch.object(sim,'Pursuer',partial(P0Car,arm=arm)):
        s,logs,arrays = sim.play(case,seed,80)
    assert s['cycles']==80 or len(s['events'])==2
    assert s['min_centre_distance']>=.6 and s['min_static_gap']>=0.
    s.update(layout=case['layout'],protocol='P0-screen-v1',arm=arm,wall_seconds=time.monotonic()-start)
    folder = Path(tempfile.mkdtemp(prefix=arm+'_'+key,dir=OUT/'staging'))
    np.savez_compressed(folder/'motion.npz',**arrays)
    b2.write(folder/'run.json',dict(summary=s,logs=logs))
    folder.rename(OUT/'episodes'/arm/key)
    return s['cycles']


def run(workers):
    samples = panel()
    prepare(samples)
    jobs = [(a,k) for k in samples for a in ARMS]
    random.Random(SEED+1).shuffle(jobs)
    pending,live,done,errors = deque(),{},Counter(),{}
    cycles = 0
    for a,k in jobs:
        path = OUT/'episodes'/a/k
        if not path.exists():
            pending.append((a,k))
        else:
            s = read(path/'run.json')['summary']
            assert s['arm']==a and str(s['seed'])+'_'+s['case']==k and (path/'motion.npz').stat().st_size>0
            done[a]+=1
            cycles+=s['cycles']
    started=time.time()
    resumed=sum(done.values())
    def update():
        progress=dict(started=started,time=time.time(),total=len(jobs),completed=sum(done.values()),
                      per_arm=dict(done),running=len(live),pending=len(pending),failed=list(errors),
                      cycles=cycles,resumed=resumed,workers=workers)
        b2.write(OUT/'progress.json',progress)
        print(time.ctime(),progress,flush=True)
    with sim.enable('cpu'), patch.object(b2.lidar,'raycast_lidar',b2.fast_scan), \
            ProcessPoolExecutor(workers,mp_context=mp.get_context('fork')) as pool:
        last=0.
        tries=Counter()
        while pending or live:
            while pending and len(live)<workers:
                a,k=pending.popleft()
                live[pool.submit(episode,a,k,*samples[k])] = a,k
            if time.monotonic()-last>10:
                update()
                last=time.monotonic()
            for fut in wait(live,timeout=5,return_when=FIRST_COMPLETED).done:
                a,k=live.pop(fut)
                try:
                    cycles+=fut.result()
                    done[a]+=1
                except Exception:
                    print('error',a,k,traceback.format_exc(),flush=True)
                    tries[a,k]+=1
                    if tries[a,k]<2:
                        pending.append((a,k))
                    else:
                        errors[a+'_'+k]=traceback.format_exc()
                        b2.write(OUT/'errors.json',errors)
    update()
    if errors or sum(done.values())!=len(jobs):
        raise RuntimeError('incomplete P0 batch')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,required=True)
    n=parser.parse_args().workers
    assert 1<=n<=len(os.sched_getaffinity(0))
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (OUT/'staging').mkdir(exist_ok=True)
        for a in ARMS:
            (OUT/'episodes'/a).mkdir(parents=True,exist_ok=True)
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        print(time.ctime(),'preflight',n,flush=True)
        run(n)
