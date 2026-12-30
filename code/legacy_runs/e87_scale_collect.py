"""Atomic, replay-checked E87 expert episodes. Consumers use schedule order."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
import fcntl
import multiprocessing as mp
from pathlib import Path
import tempfile
import time
import traceback
from unittest.mock import patch

import numpy as np
import torch

from e87_scale_maps import OUT, COUNT, b2, read, sha, sim
from e87_joint_teacher import Expert
from e87_pilot import samples
from e87_follow import SRC,load_run

EP=OUT/'episodes'
SEED=771
PROTOCOL='E87-joint-teacher-v1'


def collect(c):
    path=EP/c['case']
    assert sha(Path(c['path']))==c['sha']
    if path.exists():
        s=read(path/'run.json')['summary']
        assert s['protocol']==PROTOCOL and s['case_seed']==c['seed'] and s['map_hash']==c['map_hash']
        assert sha(path/'data.npz')==s['data_sha256'] and (path/'motion.npz').stat().st_size>0
        return s
    start=time.monotonic()
    s,logs,arrays,h=Expert().play(c,SEED)
    n=s['cycles']
    assert n==80 or len(s['events'])==2
    assert s['link']['bytes_sent']==710*n and h.shape==(2*n,4,432)
    samples(h)
    pos=arrays['history'][::100,:,0]
    frame=h[:,-1].reshape(n,2,432)
    np.testing.assert_allclose(frame[:,:,256:258]*10,pos[:-1,2:],atol=3e-6,rtol=0)
    cap=np.array([[len(row['local'][a]['captured']) for a in ('P0','P1')] for row in logs])
    np.testing.assert_array_equal(cap,frame[:,:,276])
    assert all(t['local']['P0']['joint_peer_gap']>=sim.BUFFER for t in logs)
    with tempfile.TemporaryDirectory(dir=OUT/'tmp') as tmp:
        folder=Path(tmp)/'case'
        folder.mkdir()
        np.savez_compressed(folder/'motion.npz',**arrays)
        np.savez_compressed(folder/'data.npz',frame=frame,positions=pos,boxes=arrays['boxes'])
        s.update(protocol=PROTOCOL,layout=c['layout'],controller='joint_expert',
                 wall_seconds=time.monotonic()-start,data_sha256=sha(folder/'data.npz'))
        b2.write(folder/'run.json',dict(summary=s,logs=logs))
        load_run(folder)
        folder.rename(path)
    return s


def run(workers):
    jobs=read(OUT/'schedule.json')['cases']
    assert len(jobs)==COUNT
    files=['e87_joint_teacher.py','e87_scale_maps.py','e87_scale_collect.py','e87_body.py',
           'e87_body_motion.py','e87_p0.py','e87_body_replay.py','e87_body_batch.py','e87_pilot.py',
           'e86_accel.py','e87_link.py','../solvers/disc_geometry.py']
    m=dict(protocol=PROTOCOL,seed=SEED,checkpoint=sim.actor(SEED)[1],schedule=sha(OUT/'schedule.json'),
           files={k:sha(SRC/k) for k in files})
    path=OUT/'teacher.json'
    if path.exists():
        assert read(path)==m
    else:
        b2.write(path,m)
    EP.mkdir(exist_ok=True)
    (OUT/'tmp').mkdir(exist_ok=True)
    counts=Counter()
    choices=Counter()
    errors={}
    done=set()
    contiguous=0
    start=time.time()
    def status():
        s=dict(started=start,time=time.time(),completed=len(done),ready=contiguous,total=COUNT,
               workers=workers,stats=counts,teacher_choices=choices,failed=list(errors))
        b2.write(OUT/'collect_progress.json',s)
        if len(done)%10==0 or errors:
            print(time.ctime(),s,flush=True)
    status()
    boxes,state,_=sim.load_world(jobs[0])
    p=state[4:6,0]
    np.testing.assert_array_equal(b2.lidar.raycast_lidar(p,boxes),b2.fast_scan(
            p,boxes,num_rays=256,max_range=10.,angle_offset=0.,noise_std=0.,rng=None))
    # Warm up the shared kernels before forking.
    with sim.enable('cpu'),patch.object(b2.lidar,'raycast_lidar',b2.fast_scan), \
            ProcessPoolExecutor(workers,mp_context=mp.get_context('fork')) as pool:
        for attempt in range(2):
            futures={pool.submit(collect,c):i for i,c in enumerate(jobs) if i not in done}
            for f in as_completed(futures):
                i=futures[f]
                key=jobs[i]['case']
                try:
                    s=f.result()
                    assert s['case']==key and s['checkpoint_sha256']==m['checkpoint']
                    veto=sum(s['vetoes'].get(a,0) for a in ('P0','P1'))
                    win=len(s['events'])==2
                    counts.update(cycles=s['cycles'],double=int(win),first=int(bool(s['events'])),
                                  p_veto=veto,p_clean_double=int(win and not veto))
                    for a in ('P0','P1'):
                        choices.update(s['choices'][a])
                    done.add(i)
                    errors.pop(key,None)
                    while contiguous in done:
                        contiguous+=1
                except Exception:
                    errors[key]=traceback.format_exc()
                    print(key,errors[key],flush=True)
                    b2.write(OUT/'collect_errors.json',errors)
                status()
            if not errors:
                break
    if errors:
        raise RuntimeError('incomplete teacher panel')
    assert contiguous==COUNT


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=72)
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with (OUT/'collect.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args.workers)
