"""Small paired A4 output-layer pilot. No development trajectories enter the fit."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
from functools import partial
import multiprocessing as mp
import os
from pathlib import Path
import random
import tempfile
import time
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from e87_follow import ROOT, SCREEN, SRC, P0Car, b2, load_run, read, sha, sim
from e87_refine import RefineCar
from e86_data import cases, m

OUT = ROOT/'pilot'
SEED = 771
SAMPLE_SEED = 870305
ARMS = ('point', 'disc')
FIT = dict(steps=200, batch=128, lr=.0004, weight_decay=.01, horizon=4,
           loss='smooth_l1', optimizer='AdamW', layer='out', sample_seed=SAMPLE_SEED)


def archive(c):
    return m.OUT/'train'/'menus'/(c['case']+'.npz')


def key(c):
    return f"{SEED}_{c['case']}"


def panels():
    old = read(SCREEN/'manifest.json')
    assert read(SCREEN/'audit.json')['verified'] == 480
    assert sim.actor(SEED)[1] == old['models'][str(SEED)]
    for name, digest in old['hashes'].items():
        assert sha(SRC / ('../solvers' if name == 'disc_geometry.py' else '.') / name) == digest
    train = cases('train')
    dev = sim.development_cases()
    hashes = sorted({c['map_hash'] for c in train})
    assert len(hashes) == 25 and set(hashes).isdisjoint(c['map_hash'] for c in dev)
    rng = random.Random(SAMPLE_SEED)
    chosen = []
    for digest in hashes:
        group = sorted((c for c in train if c['map_hash'] == digest), key=key)
        assert len(group) == 10
        chosen.extend(rng.sample(group, 2))
    evaluation = [c for c in dev if key(c) in old['keys']]
    assert len({key(c) for c in chosen}) == 50
    assert len({key(c) for c in evaluation}) == 40
    for c in evaluation:
        assert sha(Path(c['path'])) == old['worlds'][c['case']]
    for c in chosen:
        boxes, state, _ = sim.load_world(c)
        p = state[4:6, 0]
        np.testing.assert_array_equal(b2.lidar.raycast_lidar(p, boxes), b2.fast_scan(
            p, boxes, num_rays=256, max_range=10., angle_offset=0., noise_std=0., rng=None))
    manifest = dict(protocol='A4-head-pilot-v1', train_keys=list(map(key, chosen)),
                    keys=list(map(key, evaluation)), seed=SEED, teacher='refine05',
                    arms=list(ARMS), execution='safe05', fit=FIT, base=old['models'][str(SEED)],
                    train_worlds={key(c):sha(Path(c['path'])) for c in chosen},
                    point_data={key(c):sha(archive(c)) for c in chosen},
                    frozen=str(SCREEN/'episodes'/'safe05'), screen_sha256=sha(SCREEN/'manifest.json'),
                    hashes={name:sha(SRC/name) for name in ('e87_pilot.py', 'e87_refine.py',
                                'e87_body_replay.py', 'e86_fit.py', 'e85_eval.py')})
    return chosen, evaluation, manifest


class Teacher(RefineCar):
    def __init__(self, *args, rows):
        super().__init__(*args)
        self.rows = rows

    def propose(self, obs, detections):
        result = super().propose(obs, detections)
        assert len(self.rows) == 2*obs.cycle + self.i
        self.rows.append(self.planner.memory[self.i].sequence(obs.cycle).copy())
        return result


def samples(h):
    """E86 A4 target. Adjacent rows are different pursuers at the same instant."""
    assert h.shape == (len(h), 4, 432) and len(h) % 2 == 0 and np.isfinite(h).all()
    t = np.arange(len(h)) // 2
    np.testing.assert_array_equal(h[:, -1, 277], np.arange(len(h)) % 2)
    np.testing.assert_allclose(h[:, -1, 275]*80, t, atol=1e-4)
    lag = np.arange(3, -1, -1)
    index = np.arange(len(h))[:, None] - 2*lag*(t[:, None] >= lag)
    np.testing.assert_array_equal(h, h[index, -1])
    stride = 2*FIT['horizon']
    return h[:-stride], (h[stride:, -1, 256:258] - h[:-stride, -1, 256:258])*10


def check_teacher(folder, s):
    history_file = folder/'observations.npy'
    assert sha(history_file) == s['observation_sha256']
    h = np.load(history_file, allow_pickle=False)
    with np.load(folder/'motion.npz') as f:
        positions = f['history'][:-1:s['hz'], 2:, 0].reshape(-1, 2)
    np.testing.assert_allclose(h[:, -1, 256:258]*10, positions, rtol=0, atol=3e-6)
    samples(h)


def episode(arm, c, expected):
    dest = OUT/'episodes'/arm/key(c)
    if dest.exists():
        s = load_run(dest)['summary']
        if arm == 'teacher':
            check_teacher(dest, s)
    else:
        rows = []
        if arm == 'teacher':
            car = partial(Teacher, rows=rows)
            actor = sim.actor
        else:
            car = partial(P0Car, arm='safe05')
            path = OUT/(arm+'.pt')
            assert sha(path) == expected
            net, _ = sim.actor(SEED)
            net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['net'])
            actor = lambda seed: (net.eval(), expected)
        start = time.monotonic()
        with sim.enable('cpu'), patch.object(sim, 'Pursuer', car), patch.object(sim, 'actor', actor):
            s, logs, arrays = sim.play(c, SEED, 80)
        s.update(arm=arm, protocol='A4-head-pilot-v1', layout=c['layout'],
                 controller='refine05' if arm == 'teacher' else 'safe05',
                 wall_seconds=time.monotonic()-start)
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            path = Path(tmp)/'episode'
            path.mkdir()
            np.savez_compressed(path/'motion.npz', **arrays)
            if arm == 'teacher':
                np.save(path/'observations.npy', np.stack(rows), allow_pickle=False)
                s.update(observation_sha256=sha(path/'observations.npy'))
            b2.write(path/'run.json', dict(summary=s, logs=logs))
            load_run(path)
            if arm == 'teacher':
                check_teacher(path, s)
            path.rename(dest)
    assert (s['seed'], s['case'], s['case_seed'], s['map_hash'], s['arm'], s['checkpoint_sha256']) == (
        SEED, c['case'], c['seed'], c['map_hash'], arm, expected)
    assert s['cycles'] == 80 or len(s['events']) == 2
    assert s['link']['bytes_sent'] == s['cycles']*710
    return s['cycles']


def fit_head(parts):
    net, _ = sim.actor(SEED)
    net.requires_grad_(False)
    net.out.requires_grad_(True)
    x, y = [torch.from_numpy(np.concatenate(group)) for group in zip(*parts)]
    with torch.no_grad():
        features = torch.cat([net.seq(net.enc(h))[0][:, -1] for h in x.split(128)])
        torch.testing.assert_close(net.out(features[:16]), net(x[:16]))
        initial = F.smooth_l1_loss(net.out(features), y).item()
    # Draw the same world, car, and fractional time for both teachers. The
    # two rollouts generally end at different times, so raw row counts differ.
    lengths = np.array([len(h)//2 for h, _ in parts])
    assert np.all(lengths > 0)
    offsets = np.cumsum(lengths)-lengths
    rng = np.random.default_rng(SAMPLE_SEED)
    opt = torch.optim.AdamW(net.out.parameters(), lr=FIT['lr'], weight_decay=FIT['weight_decay'])
    for _ in range(FIT['steps']):
        episode_id = rng.integers(len(parts), size=FIT['batch'])
        tick = offsets[episode_id] + (rng.random(FIT['batch'])*lengths[episode_id]).astype(int)
        index = 2*tick + rng.integers(2, size=FIT['batch'])
        opt.zero_grad(set_to_none=True)
        loss = F.smooth_l1_loss(net.out(features[index]), y[index])
        loss.backward()
        opt.step()
    with torch.no_grad():
        final = F.smooth_l1_loss(net.out(features), y).item()
    assert np.isfinite([initial, final]).all()
    return net.state_dict(), dict(games=len(parts), rows=len(y), train_before=initial, train_after=final)


def fit(train):
    teachers = {key(c): sha(OUT/'episodes'/'teacher'/key(c)/'observations.npy') for c in train}
    path = OUT/'fit.json'
    if path.exists():
        result = read(path)
        assert result['teacher_inputs'] == teachers and result['config'] == FIT
        for arm in ARMS:
            assert result[arm]['sha256'] == sha(OUT/(arm+'.pt'))
        return result
    result = dict(config=FIT, teacher_inputs=teachers, skipped=[])
    data = {a:[] for a in ARMS}
    for c in train:
        with np.load(archive(c), allow_pickle=False) as f:
            old = f['h']
        new = np.load(OUT/'episodes'/'teacher'/key(c)/'observations.npy', allow_pickle=False)
        np.testing.assert_allclose(old[:2, -1, 256:258], new[:2, -1, 256:258], atol=1e-6)
        pair = (samples(old), samples(new))
        if any(len(x) == 0 for x, _ in pair):
            result['skipped'].append(key(c))
            continue
        for arm, batch in zip(ARMS, pair):
            data[arm].append(batch)
    for arm in ARMS:
        state, info = fit_head(data[arm])
        checkpoint = OUT/(arm+'.pt')
        temp = checkpoint.with_suffix('.tmp')
        torch.save(dict(net=state), temp)
        temp.replace(checkpoint)
        result[arm] = dict(**info, sha256=sha(checkpoint))
        print(arm, result[arm], flush=True)
    b2.write(path, result)
    return result


def run(workers):
    train, dev, manifest = panels()
    path = OUT/'manifest.json'
    if path.exists():
        assert read(path) == manifest, 'pilot inputs or code changed'
    else:
        b2.write(path, manifest)
    for arm in ('teacher', *ARMS):
        (OUT/'episodes'/arm).mkdir(exist_ok=True, parents=True)
    started, done, cycles = time.time(), Counter(), 0

    def publish(phase, failed=None):
        state = dict(phase=phase, started=started, time=time.time(), total=len(train)+2*len(dev),
                     completed=sum(done.values()), per_arm=done, cycles=cycles, workers=workers,
                     failed=failed or [])
        b2.write(OUT/'progress.json', state)
        print(time.ctime(), state, flush=True)

    with patch.object(b2.lidar, 'raycast_lidar', b2.fast_scan), \
            ProcessPoolExecutor(workers, mp_context=mp.get_context('fork')) as pool:
        for phase in ('collect', 'evaluate'):
            if phase == 'collect':
                jobs = [('teacher', c, manifest['base']) for c in train]
            else:
                publish('fit')
                fit_result = fit(train)
                jobs = [(a, c, fit_result[a]['sha256']) for c in dev for a in ARMS]
            publish(phase)
            futures = {pool.submit(episode, *job):job for job in jobs}
            for future in as_completed(futures):
                arm, case, _ = futures[future]
                try:
                    cycles += future.result()
                except Exception:
                    for queued in futures:
                        queued.cancel()
                    publish('failed', [arm+'_'+key(case)])
                    raise
                done[arm] += 1
                publish(phase)
    publish('complete')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=6)
    count = parser.parse_args().workers
    assert 1 <= count <= len(os.sched_getaffinity(0))
    if os.nice(0) < 10:
        os.nice(10-os.nice(0))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(count)
