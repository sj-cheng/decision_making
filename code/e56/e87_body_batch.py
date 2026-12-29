"""Paired B2 disc replay. One writer, restartable from per-episode results."""
import argparse
import csv
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from unittest.mock import patch

import numpy as np
import torch
from numba import njit

import e87_body as sim
from solvers import e50_lidar_map as lidar

OUT = sim.BODY / 'B2_600_v2'
OLD = sim.ROOT / 'analysis_1228' / 'titan.csv'
SEEDS = (771, 772, 773)


@njit(cache=True)
def distances(sensor, boxes, directions, limit):
    """E50 noiseless ray/box kernel. Keep NumPy trigonometry and scalar order."""
    hits = np.full(len(directions), limit)
    for k, direction in enumerate(directions):
        for box in boxes:
            t0, t1 = -np.inf, np.inf
            valid = True
            for axis in range(2):
                if abs(direction[axis]) < 1e-12:
                    if not box[axis, 0] <= sensor[axis] <= box[axis, 1]:
                        valid = False
                        break
                else:
                    a = (box[axis, 0] - sensor[axis]) / direction[axis]
                    b = (box[axis, 1] - sensor[axis]) / direction[axis]
                    t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
            if valid and t1 >= max(t0, 0.):
                hits[k] = min(hits[k], max(0., t0))
    return hits


def fast_scan(sensor_position, obstacles, *, num_rays, max_range, angle_offset, noise_std, rng):
    assert not noise_std and max_range > 0 and num_rays > 0
    angles = float(angle_offset) + np.arange(num_rays) * (2*np.pi/num_rays)
    dirs = np.column_stack((np.cos(angles), np.sin(angles)))
    return angles, distances(np.asarray(sensor_position, float), np.asarray(obstacles, float).reshape(-1, 2, 2),
                             dirs, float(max_range))


def write(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2)+'\n')
    tmp.replace(path)


def schedule():
    cs = sim.development_cases()
    assert len(cs) == len({c['case'] for c in cs}) == 200
    assert len({c['map_hash'] for c in cs}) == 20
    with OLD.open() as f:
        old = {(int(r['seed']), r['case']): r for r in csv.DictReader(f) if r['arm']=='B2'}
    assert len(old) == 600 and sum(int(r['captures']) == 2 for r in old.values()) == 501
    jobs = []
    for c in cs:
        for seed in SEEDS:
            r = old[seed, c['case']]
            assert (r['hash'], int(r['case_seed']), int(r['layout'])) == (c['map_hash'], c['seed'], c['layout'])
            jobs.append((seed, c))
    random.Random(870102).shuffle(jobs)
    return jobs


def destination(job):
    seed, c = job
    return OUT/'episodes'/f"{seed}_{c['case']}"


def episode(job):
    seed, case = job
    begin = time.monotonic()
    summary, logs, arrays = sim.play(case, seed, 80)
    assert summary['cycles'] == 80 or len(summary['events']) == 2
    assert summary['min_centre_distance'] >= .6 and summary['min_static_gap'] >= 0.
    summary.update(layout=case['layout'], wall_seconds=time.monotonic()-begin)
    dest = destination(job)
    tmp = Path(tempfile.mkdtemp(prefix=dest.name+'_', dir=OUT/'staging'))
    np.savez_compressed(tmp/'motion.npz', **arrays)
    write(tmp/'run.json', dict(summary=summary, logs=logs))
    tmp.rename(dest)
    return summary


def run(workers):
    jobs = schedule()
    started = time.time()
    results, pending, live, failed = {}, [], {}, {}
    for job in jobs:
        path = destination(job)
        if path.exists():
            s = json.loads((path/'run.json').read_text())['summary']
            assert (path/'motion.npz').stat().st_size > 0 and s['seed']==job[0] and s['case']==job[1]['case']
            results[path.name] = s
        else:
            pending.append(job)
    resumed = len(results)
    def progress():
        status = dict(time=time.time(), started=started, resumed=resumed, workers=workers, total=len(jobs),
                      running=len(live), pending=len(pending), completed=len(results),
                      failed=list(failed), doubles=sum(len(r['events'])==2 for r in results.values()),
                      cycles=sum(r['cycles'] for r in results.values()))
        write(OUT/'progress.json', status)
        print(time.ctime(), status, flush=True)
    if pending:
        with sim.enable('cpu'), patch.object(lidar, 'raycast_lidar', fast_scan), \
                ProcessPoolExecutor(workers, mp_context=mp.get_context('fork')) as pool:
            last = 0.
            while pending or live:
                while pending and len(live)<workers:
                    job = pending.pop()
                    live[pool.submit(episode, job)] = job
                if time.monotonic()-last > 10:
                    progress()
                    last = time.monotonic()
                for f in wait(live, timeout=5, return_when=FIRST_COMPLETED).done:
                    job = live.pop(f)
                    key = destination(job).name
                    try:
                        results[key] = f.result()
                    except Exception:
                        failed[key] = traceback.format_exc()
                        write(OUT/'errors.json', failed)
                        print(key, failed[key], flush=True)
    progress()
    if failed or len(results)!=600:
        raise RuntimeError('incomplete batch, see errors.json')
    write(OUT/'complete.json', results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, required=True)
    args = parser.parse_args()
    assert 1 <= args.workers <= len(os.sched_getaffinity(0))
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for folder in ('episodes', 'staging'):
            (OUT/folder).mkdir(exist_ok=True)
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        print(time.ctime(), 'preflight', args.workers, flush=True)
        cases = sim.development_cases()
        digests = {str(s): sim.actor(s)[1] for s in SEEDS}
        for case in cases[::10]:
            boxes, state, _ = sim.load_world(case)
            pos = state[:2, 0].copy()
            ref = lidar.raycast_lidar(pos, boxes)
            fast = fast_scan(pos, boxes, num_rays=256, max_range=10., angle_offset=0., noise_std=0., rng=None)
            np.testing.assert_array_equal(ref, fast)
        paths = [Path(__file__), Path(sim.__file__), Path('../solvers/disc_geometry.py'),
                 Path('e87_body_motion.py'), OLD, sim.ROOT/'development/cases.json']
        manifest = dict(protocol='B2-disc-0.30-v2', models=digests, cycles=80,
                        sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
        stamp = OUT/'manifest.json'
        if stamp.exists():
            assert json.loads(stamp.read_text()) == manifest
        else:
            write(stamp, manifest)
        run(args.workers)


if __name__=='__main__':
    main()
