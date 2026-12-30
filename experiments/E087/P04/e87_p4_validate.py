"""Mirror P4 training metadata and validate the first update across each budget.

The main-host launcher uses code/legacy_runs as its working directory. --once only syncs files and status.
Normal operation waits for the three P0 panels before using the CPU pool.
"""
import argparse
import fcntl
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

import torch

# Legacy modules still read their source lists relative to code/legacy_runs.
_CODE = Path(__file__).resolve().parents[3] / "code/legacy_runs"
sys.path.insert(1, str(_CODE))
if __name__ == "__main__":
    os.chdir(_CODE)

import e87_p4_eval as ev
from e87_p3_validate import HOST, SSH
from e87_p4_train import ARMS, ROOT, SEED, goal, r, sources

REMOTE = ROOT.as_posix().replace('/data2/', '/data1/', 1)
CACHE = ROOT / 'titan'
BUDGETS = [(name, step) for step in (30000, 100000) for name in ARMS if step <= goal(name)]
POLL = 15


def require(valid, reason):
    if not valid:
        raise ValueError(reason)


def rsync(src, dst, *filters):
    subprocess.run(['rsync', '-rt', '--checksum', '--timeout=60', '-e', shlex.join(SSH),
                    *filters, HOST + ':' + REMOTE + '/' + src, str(dst)],
                   check=True, timeout=150)


def checkpoint(folder, name, ready, target, manifest):
    # ready[i].hash is the *input* to update i+1. The policy to evaluate
    # is the output of that update, possibly the very last training file.
    i = next((k for k, row in enumerate(ready) if row['steps'] >= target), None)
    if i is None:
        return None
    group = f'{name}_{target}'
    policy = folder / f'policy_{i+1:05}.pt'
    proof = CACHE / (group + '.json')
    meta = dict(group=group, seed=SEED, batch=i+1, steps=ready[i]['steps'],
                previous_steps=ready[i-1]['steps'] if i else 0, manifest=r.sha(manifest),
                input_sha256=ready[i]['hash'], path=policy.relative_to(CACHE).as_posix())
    existing = r.read(proof) if proof.exists() else None
    if existing:
        require(all(existing[k] == value for k, value in meta.items()), group + ' changed batch')
        meta['sha256'] = existing['sha256']
    if not existing or not policy.exists() or r.sha(policy) != meta['sha256']:
        remote = shlex.quote(REMOTE + '/' + folder.relative_to(CACHE).as_posix())
        cmd = (f'cd {remote} && if test -f {policy.name}; then '
               f'sha256sum policy_{i:05}.pt {policy.name}; fi')
        lines = subprocess.check_output(SSH + [HOST, cmd], text=True, timeout=45).splitlines()
        if not lines:
            return None  # Rollouts are complete, but fit has not published this update.
        before, after = (line.split()[0] for line in lines)
        require(before == ready[i]['hash'], group + ' input weight hash mismatch')
        require(not existing or after == existing['sha256'], group + ' weight was replaced')
        meta['sha256'] = after
        if not policy.exists() or r.sha(policy) != after:
            tmp = policy.with_suffix('.partial')
            rsync(meta['path'], tmp)
            require(r.sha(tmp) == after, group + ' download hash mismatch')
            tmp.replace(policy)
        ck = torch.load(policy, map_location='cpu', weights_only=True)
        require((ck['arm'], ck['seed'], ck['steps']) == (name[:2], SEED, meta['steps'])
                and ck['actor'], group + ' wrong training checkpoint')
    if i+1 < len(ready):
        require(ready[i+1]['hash'] == meta['sha256'], group + ' next rollout hash mismatch')
    if not existing:
        r.write(proof, meta)
        print(time.ctime(), 'verified', meta, flush=True)
    return meta


def pull():
    # rsync publishes via rename. Exclude every rollout, resume file and
    # unselected policy. An arm still waiting in the GPU queue may be absent.
    train = CACHE / 'train'
    train.mkdir(exist_ok=True, parents=True)
    rsync('train/', str(train) + '/', '--exclude=data/', '--include=*/',
          '--include=manifest.json', '--include=collect.json', '--include=fit.json',
          '--include=ready/*.json', '--exclude=*')
    schedule = r.sha(r.PREV / 'schedule.json')
    status, selected = {}, {}
    for name in ARMS:
        manifest = train / name / 'manifest.json'
        if not manifest.exists():
            status[name] = dict(phase='queued')
            continue
        arm = name[:2]
        n = r.ARMS[arm]
        expected = dict(variant=name, seed=SEED, goal=goal(name), batch=n, sources=sources(name),
                        schedule=schedule, protocol='local-disc-common-5Hz')
        require(r.read(manifest) == expected, name + ' training manifest mismatch')
        folder = manifest.parent / arm / str(SEED)
        state = status[name] = {}
        for key in ('collect', 'fit'):
            file = folder / (key + '.json')
            row = state[key] = r.read(file) if file.exists() else None
            if row:
                require((row['arm'], row['seed'], row['goal']) == (arm, SEED, goal(name)),
                        name + ' invalid ' + key)
        state['phase'] = (state['collect'] or {}).get('phase', 'starting')
        ready = []
        previous = 0
        for file in sorted((folder / 'ready').glob('*.json')):
            row = r.read(file)
            i = len(ready)
            require(file.name == f'{i:05}.json' and row['batch'] == i and row['n'] == n
                    and n <= row['steps'] - previous <= 80*n, name + ' invalid ' + file.name)
            previous = row['steps']
            ready.append(row)
        state['ready_steps'] = previous
        fit = state['fit']
        if fit and 0 < fit['batch'] <= len(ready):
            require(ready[fit['batch']-1]['steps'] == fit['steps'], name + ' fit steps mismatch')
        for variant, target in BUDGETS:
            if variant == name:
                meta = checkpoint(folder, name, ready, target, manifest)
                if meta:
                    selected[meta['group']] = meta
    snapshot = dict(time=time.time(), status=status, checkpoints=selected)
    r.write(CACHE / 'snapshot.json', snapshot)
    return snapshot


def validate(snapshot, cap):
    if not all((ROOT / 'eval' / panel / 'scores.json').is_file()
               for panel in ('fair', 'tree', 'dev')):
        return False
    # One process pool at a time. Return after one group so the next sync
    # happens even when several policies arrive together.
    completed = 0
    for name, target in BUDGETS:
        group = f'{name}_{target}'
        meta = snapshot['checkpoints'].get(group)
        if meta is None:
            continue
        policy = CACHE / meta['path']
        scores = ROOT / 'eval' / group / 'scores.json'
        if not scores.exists():
            print(time.ctime(), 'validating', group, meta['steps'], flush=True)
            ev.batch(group, cap, policy)
            return None  # Refresh the queue immediately after each completed panel.
        # jobs checks the entire evaluation manifest, including panel and
        # dependencies, even for a restart after scores were already published.
        jobs = ev.jobs(group, policy)
        require(len(jobs) == 50 and r.read(scores)[name]['games'] == 50,
                group + ' incomplete validation')
        completed += 1
    return completed == len(BUDGETS)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--once', action='store_true', help='refresh checkpoint cache only')
    ap.add_argument('--cap', type=int, default=50, choices=range(2, 51), metavar='2..50')
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    CACHE.mkdir(exist_ok=True, parents=True)
    with (CACHE / 'validate.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                snapshot = pull()
            except (subprocess.SubprocessError, OSError) as exc:
                if args.once:
                    raise
                print(time.ctime(), 'sync unavailable, retrying', exc, flush=True)
                time.sleep(POLL)
                continue
            if args.once:
                print({a: row.get('ready_steps', row['phase']) for a, row in snapshot['status'].items()})
                return
            done = validate(snapshot, args.cap)
            if done:
                print(time.ctime(), 'all validations complete', flush=True)
                return
            if done is False:
                time.sleep(POLL)


if __name__ == '__main__':
    main()
