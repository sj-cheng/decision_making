"""P5 replicas of P4 A5F. Run e87_p5_nte_train.py {772,773} both on TITAN."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from unittest.mock import patch

import torch
import e87_p4_train as p4
import e87_r_teacher as teacher
from e87_p4_train import fit, r

ROOT = p4.ROOT.parent / 'parallel5'
NAME, ARM = 'A5F', 'A5'
SEEDS = (772, 773)
BUDGETS = (30000, 100000)
# SHA256 of the P4 train/A5F/manifest.json for seed 771, including the schedule.
REFERENCE = '1cd093b8c5813c1375b3146975b9410ae80bb448f478bca5dfe18ddc25b8a85e'


def folder(seed):
    if seed not in SEEDS:
        raise ValueError(f'unsupported P5 replica {seed}')
    return ROOT / 'train' / NAME / ARM / str(seed)


def manifest(seed):
    meta = dict(variant=NAME, seed=771, goal=p4.goal(NAME), batch=r.ARMS[ARM],
                sources=p4.sources(NAME), schedule=r.sha(r.PREV / 'schedule.json'),
                protocol='local-disc-common-5Hz')
    original = (json.dumps(meta, ensure_ascii=False) + '\n').encode()
    if hashlib.sha256(original).hexdigest() != REFERENCE:
        raise ValueError('P4 A5F sources, protocol or schedule changed')
    meta.update(seed=seed, level=3, budgets=list(BUDGETS), reference_sha256=REFERENCE)
    meta['sources'][Path(__file__).name] = r.sha(Path(__file__))
    return meta


def freeze(path, value):
    if path.exists():
        if r.read(path) != value:
            raise ValueError(f'inconsistent provenance at {path}')
    else:
        r.write(path, value)


def publish(seed, last_batch):
    """Expose the first *updated* policy crossing each budget. Also repairs interrupted exports."""
    work = folder(seed)
    previous = 0
    for i in range(last_batch):
        ready = r.read(work / 'ready' / f'{i:05}.json')
        steps, n = ready['steps'], r.ARMS[ARM]
        assert ready['batch'] == i and ready['n'] == n and n <= steps - previous <= 80*n
        for budget in BUDGETS:
            if not previous < budget <= steps:
                continue
            source = work / f'policy_{i+1:05}.pt'
            assert r.sha(work / f'policy_{i:05}.pt') == ready['hash']
            ck = torch.load(source, map_location='cpu', weights_only=True)
            assert (ck['arm'], ck['seed'], ck['steps']) == (ARM, seed, steps) and ck['actor']
            target = work / f'checkpoint_{budget}.pt'
            digest = r.sha(source)
            if not target.exists():
                tmp = target.with_suffix('.partial')
                shutil.copyfile(source, tmp)
                assert r.sha(tmp) == digest
                tmp.replace(target)
            assert r.sha(target) == digest
            proof = dict(group=f'{NAME}_{budget}', seed=seed, batch=i+1, steps=steps,
                         previous_steps=previous, manifest=r.sha(work / 'manifest.json'),
                         input_sha256=ready['hash'], path=target.relative_to(ROOT).as_posix(),
                         policy=source.name, sha256=digest)
            freeze(target.with_suffix('.json'), proof)
        previous = steps
    return previous


def learn(seed):
    work = folder(seed)
    resume = work / 'resume.pt'
    if resume.exists():
        state = torch.load(resume, map_location='cpu', weights_only=True)
        # fit.fit republishes the last policy first if interrupted between its
        # resume and policy writes. Re-export complete earlier batches here.
        last = state['batch']
        publish(seed, last - int(not (work / f'policy_{last:05}.pt').exists()))

    def report(path, row):
        if path == work / 'fit.json':
            if any(row['steps'] >= b and not (work / f'checkpoint_{b}.json').exists()
                   for b in BUDGETS):
                publish(seed, row['batch'])
        r.write(path, row)

    with patch.object(fit, 'write', report):
        fit.fit(ARM, seed, BUDGETS[-1])
    state = torch.load(resume, map_location='cpu', weights_only=True)
    steps = publish(seed, state['batch'])
    assert steps == state['steps'] and steps >= BUDGETS[-1]
    status = work / 'fit.json'
    if not status.exists() or not r.read(status)['complete']:
        r.write(status, dict(arm=ARM, seed=seed, batch=state['batch'], steps=steps,
                             goal=BUDGETS[-1], complete=True, recovered=True, time=time.time()))


def train(seed, role):
    work = folder(seed)
    meta = manifest(seed)
    work.mkdir(exist_ok=True, parents=True)
    with (work / f'{role}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (work / 'manifest.lock').open('a') as gate:
            fcntl.flock(gate, fcntl.LOCK_EX)
            path = work / 'manifest.json'
            if not path.exists() and any(p.suffix != '.lock' for p in work.iterdir()):
                raise ValueError(f'unidentified training artifacts in {work}')
            freeze(path, meta)
        initial = work / 'policy_00000.pt'
        if initial.exists():
            ck = torch.load(initial, map_location='cpu', weights_only=True)
            assert (ck['arm'], ck['seed']) == (ARM, seed)
            torch.manual_seed(seed)
            r.networks(ARM)[0].load_state_dict(ck['actor'])
            torch.manual_seed(seed)
            expected = r.networks(ARM)[0].state_dict()
            assert all(torch.equal(v, ck['actor'][k]) for k, v in expected.items())
        print(time.ctime(), NAME, seed, role, work, flush=True)
        # Keep even the one adjusted training spawn (teacher.resolve) in P5.
        with patch.object(r, 'ROOT', work.parents[1]), patch.object(fit, 'ROOT', work.parents[1]), \
                patch.object(teacher, 'OUT', work), patch.object(r, 'fast', p4.speed.fast), \
                patch.object(r, 'Policy', lambda arm, actor, s, eps: p4.policy(NAME, actor, s, eps)):
            if role == 'fit':
                if not torch.cuda.is_available():
                    raise RuntimeError('A5F learner needs a visible CUDA device')
                learn(seed)
            else:
                r.collect(ARM, seed, BUDGETS[-1])


def both(seed):
    """Isolate CUDA from the fork-based sampler and stop the peer on failure."""
    def stop(signum, frame):
        raise SystemExit(128 + signum)

    children = []
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(sig, stop)
    try:
        for role in ('fit', 'roll'):
            cmd = [sys.executable, '-u', __file__, str(seed), role]
            children.append(subprocess.Popen(cmd, start_new_session=True))
        while children:
            for child in children.copy():
                code = child.poll()
                if code is not None:
                    if code:
                        raise subprocess.CalledProcessError(code, child.args)
                    children.remove(child)
            time.sleep(.5)
    finally:
        for child in children:
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            child.wait()


if __name__ == '__main__':
    os.chdir(Path(__file__).resolve().parent)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('seed', type=int, choices=SEEDS)
    parser.add_argument('role', choices=('both', 'roll', 'fit'))
    args = parser.parse_args()
    if not __debug__:
        parser.error('training requires runtime assertions')
    if args.role == 'both':
        both(args.seed)
    else:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        train(args.seed, args.role)
