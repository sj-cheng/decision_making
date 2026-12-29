"""Resume isolated P0 and P1 panels. Every published episode has passed replay."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
from functools import partial
import multiprocessing as mp
import os
from pathlib import Path
import tempfile
import time
import traceback
from unittest.mock import patch

import numpy as np
import torch

import e87_body_batch as b2
from e87_body_replay import load_run
from e87_p0_batch import OUT as SCREEN, P0Car, read, sha, sim
from e87_p1 import methods
from e87_p1.evaluation import evaluate_case, PROTOCOL

ROOT = sim.BODY/'followup_v1'
SRC = Path(__file__).resolve().parent
P1 = {'B2-common': methods.b2, 'Pierson-local': methods.voronoi, 'DACOOP-A-local': methods.dacoop}


def directory(batch, arm):
    return ROOT/batch/(PROTOCOL if batch=='P1' else 'episodes')/arm


def prepare(batch):
    previous = read(SCREEN/'manifest.json')
    assert read(SCREEN/'audit.json')['verified']==480
    assert read(b2.OUT/'audit.json')['verified']==600
    files = [SRC/filename for filename in previous['hashes'] if (SRC/filename).is_file()]
    files.append(SRC/'../solvers/disc_geometry.py')
    assert all(sha(p)==previous['hashes'][p.name] for p in files)
    files += [Path(__file__).resolve(), SRC/'e87_body_replay.py']
    assert all(sim.actor(s)[1]==previous['models'][str(s)] for s in b2.SEEDS)
    screen = set(previous['keys'])
    rows = [(f"{s}_{c['case']}",s,c) for s,c in b2.schedule()]
    assert len(screen)==120 and screen <= {r[0] for r in rows}
    weights = {}
    if batch=='P1':
        arms = list(P1)
        files += [SRC/'e87_p1'/f for f in ('methods.py','evaluation.py','api.py','voronoi.py',
                                           'dacoop/adapter.py','dacoop/upstream.json')]
        for a,make in P1.items():
            m = make()
            assert m.name==a
            if m.factory:
                m.factory(0,771)
            weights[a]=m.weights
        rows = [r for r in rows if r[1]==771]
    elif batch=='P0':
        arms = ['intercept']
        rows = [r for r in rows if r[0] not in screen]
    else:
        arms = ['refine05']
        files.append(SRC/'e87_refine.py')
        rows = [r for r in rows if r[0] in screen]
    assert len(rows)=={'P0':480,'P1':200,'refine':120}[batch]
    worlds = {}
    for _,s,c in rows:
        if c['case'] in worlds:
            continue
        worlds[c['case']] = sha(Path(c['path']))
        boxes,state,_ = sim.load_world(c)
        p = state[4:6,0].copy()
        np.testing.assert_array_equal(b2.lidar.raycast_lidar(p, boxes), b2.fast_scan(
            p, boxes, num_rays=256, max_range=10., angle_offset=0., noise_std=0., rng=None))
    manifest = dict(keys=[r[0] for r in rows],arms=arms,worlds=worlds,weights=weights,
                    models=previous['models'],hashes={os.path.relpath(p,SRC):sha(p) for p in files})
    path = ROOT/batch/'manifest.json'
    if path.exists():
        assert read(path)==manifest, 'changed panel or code, use a separate version'
    else:
        b2.write(path,manifest)
    for a in arms:
        directory(batch,a).mkdir(exist_ok=True,parents=True)
    return [(batch,a,*row) for row in rows for a in arms]


def confirm_prefix(path, ref, summary):
    old=read(ref/'run.json')['summary']
    assert all(old[f]==summary[f] for f in ('case','seed','map_hash','case_seed','checkpoint_sha256','radius'))
    assert old['events'][:1]==summary['events'][:1]
    end = round(old['events'][0]['time']*100)+1 if old['events'] else 8001
    with np.load(ref/'motion.npz') as a,np.load(path/'motion.npz') as b:
        np.testing.assert_array_equal(a['history'][:end],b['history'][:end])


def episode(batch,arm,key,seed,case):
    dest = directory(batch,arm)/key
    if dest.exists():
        s = load_run(dest)['summary']
    elif batch=='P1':
        s = evaluate_case(P1[arm](),case['case'],seed,ROOT/batch)
    else:
        if batch=='P0':
            car = partial(P0Car,arm=arm)
            ref = b2.OUT/'episodes'/key
        else:
            from e87_refine import RefineCar
            car = RefineCar
            ref = SCREEN/'episodes'/'safe05'/key
        start = time.monotonic()
        with sim.enable('cpu'),patch.object(sim,'Pursuer',car):
            s,logs,arrays=sim.play(case,seed,80)
        s.update(protocol='P0-screen-v1',arm=arm,layout=case['layout'],panel=batch,
                 wall_seconds=time.monotonic()-start)
        assert s['cycles']==80 or len(s['events'])==2
        assert s['link']['bytes_sent']==s['cycles']*710
        with tempfile.TemporaryDirectory(dir=ROOT/batch) as tmp:
            path=Path(tmp)/'episode'
            path.mkdir()
            np.savez_compressed(path/'motion.npz',**arrays)
            b2.write(path/'run.json',dict(summary=s,logs=logs))
            load_run(path)
            confirm_prefix(path,ref,s)
            path.rename(dest)
    assert (s['arm'],s['seed'],s['case'],s['map_hash'],s['case_seed'])==(
        arm,seed,case['case'],case['map_hash'],case['seed'])
    return s['cycles']


def run(batch, workers):
    out=ROOT/batch
    jobs=prepare(batch)
    start=time.time()
    done,failures=Counter(),{}
    cycles=0
    def progress():
        status=dict(started=start,time=time.time(),workers=workers,completed=sum(done.values()),
                    per_arm=done,cycles=cycles,failed=list(failures),total=len(jobs))
        b2.write(out/'progress.json',status)
        print(time.ctime(),status,flush=True)
    progress()
    with patch.object(b2.lidar,'raycast_lidar',b2.fast_scan), \
            ProcessPoolExecutor(workers,mp_context=mp.get_context('fork')) as pool:
        pending={pool.submit(episode,*job):job for job in jobs}
        last=start
        for future in as_completed(pending):
            _,arm,key,*_=pending[future]
            try:
                cycles+=future.result()
                done[arm]+=1
            except Exception:
                failures[arm+'_'+key]=traceback.format_exc()
                print(arm,key,traceback.format_exc(),flush=True)
                b2.write(out/'errors.json',failures)
            if sum(done.values())<=3 or time.time()-last>=5:
                progress()
                last=time.time()
    progress()
    if failures:
        raise RuntimeError('incomplete panel, rerun to verify saved rows and resume')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('batch', choices=['P0','P1','refine'])
    ap.add_argument('workers', type=int)
    args=ap.parse_args()
    assert 1<=args.workers<=len(os.sched_getaffinity(0))
    root=ROOT/args.batch
    root.mkdir(exist_ok=True,parents=True)
    with (root/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        run(args.batch,args.workers)
