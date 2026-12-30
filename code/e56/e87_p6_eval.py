"""P6 paired evaluation. One resumable queue for existing and pending models."""
import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import multiprocessing as mp
import os
from pathlib import Path
import random
import time
import traceback
from unittest.mock import patch

import torch
import e87_p5_eval as prev
import e87_p6_policy as local
from e87_p6_maps import BASE, PANELS, P4, ROOT, r
from e87_r_cpu import usage, apply

ev = prev.ev
EV = ROOT / 'eval'
SEEDS = prev.SEEDS
BASE_ARMS = local.BASE + ('B2-common', 'A5F')
name, policy, fixed = prev.name, prev.policy, prev.fixed


def matrix():
    for a in local.SPREAD + local.LEARNED:
        yield 'development', 771, a
    for a in BASE_ARMS + local.LEARNED:
        for seed in SEEDS:
            yield 'holdout', seed, a


def reused():
    """Reference earlier 771 runs on the identical development panel."""
    result = {}
    for a in ('F2', 'F2fix', 'V2', 'V2fix', 'B2-common', 'A5F'):
        tag = name(('development', 771, a))
        if a == 'F2':
            d = P4 / 'eval/dev'
        elif a in ('B2-common', 'A5F'):
            d = prev.EV / 'cross'
        else:
            d = prev.EV / tag
        assert r.read(d / 'scores.json')[a]['games'] == 120
        result[tag] = dict(path=str(d.relative_to(BASE)), manifest=r.sha(d / 'manifest.json'),
                           scores=r.sha(d / 'scores.json'))
    return result


def ranker(a, seed):
    if a not in local.LEARNED:
        return prev.ranker(a, seed)
    folder = ROOT / 'models' / a / str(seed)
    if not (folder / 'verified.json').is_file():
        return None
    path = folder / 'model.pt'
    proof = r.read(folder / 'done.json')
    assert proof['seed'] == seed and proof['status'] == 'complete'
    assert proof['model_sha256'] == r.sha(path)
    saved = torch.load(path, map_location='cpu', weights_only=True)
    assert saved['seed'] == seed
    local.build(a, path)
    return path


def tasks(key, cases, revision):
    panel, seed, a = key
    w, h = policy(a, seed), ranker(a, seed)
    if a in local.LEARNED and h is None:
        return None
    assert w is not None and (h is not None) == a.startswith('V')
    folder = EV / name(key)
    folder.mkdir(exist_ok=True)
    digest = r.sha(w)
    meta = dict(panel=panel, seed=seed, arm=a, weight=digest, ranker=r.sha(h) if h else None,
                plan=revision)
    sha = fixed(folder / 'manifest.json', meta)
    return [(name(key), a, c, w, digest, sha, seed, h) for c in cases[panel]]


def one(job):
    seed, checkpoint = job[-2:]
    original = ev.setup

    def setup(ctx, arm, weight, digest):
        if arm in local.ARMS:
            ctx.enter_context(patch.object(ev.sim, 'Pursuer', local.build(arm, checkpoint)))
        else:
            original(ctx, arm, weight, digest)

    with patch.object(ev, 'SEED', seed), patch.object(ev, 'ROOT', ROOT), patch.object(ev, 'setup', setup):
        return ev.run(job[:6])[1]


def prepare():
    cases = {k: r.read(x) for k, x in PANELS.items()}
    assert len(cases['development']) == 120 and len(cases['holdout']) == 200
    for group in cases.values():
        for c in group:
            assert r.sha(BASE / c['path']) == c['sha']
        random.Random(876002).shuffle(group)
    schedule = list(matrix())
    files = prev.script_versions()
    for f in ('e87_p6_maps.py', 'e87_p6_policy.py', 'e87_p6_eval.py',
              'e85_eval.py', 'e85_fast.py', 'e86_fit.py'):
        files[f] = r.sha(Path(f))
    plan = dict(protocol='P4-disc-5Hz', radius=.3, seconds=80, files=files,
                panels={k: r.sha(x) for k, x in PANELS.items()}, matrix=[list(k) for k in schedule],
                counts={name(k): len(cases[k[0]]) for k in schedule}, reused=reused())
    EV.mkdir(parents=True, exist_ok=True)
    return cases, schedule, plan, fixed(EV / 'plan.json', plan)


def main(cap):
    cases, schedule, plan, revision = prepare()
    remaining = schedule.copy()
    jobs, live = {}, {}
    scores = {name(k): Counter() for k in schedule}
    total = sum(plan['counts'].values())
    done, errors = set(), []
    tries, rounds = Counter(), Counter()
    start = last = scan = time.time()
    previous = usage()
    n = len(os.sched_getaffinity(0))
    cap = min(cap, n)
    limit = min(cap, 4)

    def status():
        d = dict(time=time.time(), start=start, total=total, live=len(live), limit=limit,
                 completed=sum(s['games'] for s in scores.values()),
                 pending_models=[name(k) for k in remaining], errors=errors, retries=sum(tries.values()),
                 done=sorted(done), running={g: len(q) for g, q in jobs.items() if g not in done}, scores=scores)
        r.write(EV / 'progress.json', d)

    def scan_tasks():
        for key in remaining.copy():
            q = tasks(key, cases, revision)
            if q:
                jobs[name(key)] = deque(q)
                remaining.remove(key)
                print(time.ctime(), 'unlocked', name(key), len(q), flush=True)

    scan_tasks()
    status()
    with ProcessPoolExecutor(cap, mp_context=mp.get_context('fork')) as pool:
        while len(done) < len(schedule):
            t = time.time()
            if remaining and t - scan >= 12:
                scan_tasks()
                scan = t
            if t - last >= 3:
                cur = usage()
                busy = 1 - (cur[1] - previous[1]) / max(1, cur[0] - previous[0])
                previous, last = cur, t
                ceiling = cap if (ROOT / 'value/main.done.json').exists() else min(20, cap)
                limit = max(1, min(ceiling, limit + min(8, round((.965 - busy) * n))))
                apply(list(pool._processes), limit if len(live) > limit else n)
            while len(live) < limit:
                available = [g for g, q in jobs.items() if q]
                if not available:
                    break
                g = min(available, key=lambda tag: (not tag.startswith('development'), rounds[tag]))
                job = jobs[g].popleft()
                rounds[g] += 1
                live[pool.submit(one, job)] = job
            status()
            if not live:
                if errors:
                    raise RuntimeError(errors)
                time.sleep(6)
                continue
            ready, _ = wait(live, timeout=2, return_when=FIRST_COMPLETED)
            for f in ready:
                job = live.pop(f)
                g = job[0]
                try:
                    result = f.result()
                except Exception:
                    traceback.print_exc()
                    k = g + '/' + job[2]['case']
                    tries[k] += 1
                    if tries[k] < 3:
                        jobs[g].append(job)
                    else:
                        errors.append(k)
                    if len(errors) >= 5:
                        raise
                    continue
                scores[g].update(result)
                if scores[g]['games'] == plan['counts'][g]:
                    r.write(EV / g / 'scores.json', {job[1]: scores[g]})
                    done.add(g)
                    print(time.ctime(), 'complete', g, scores[g], flush=True)
    assert not errors
    status()
    r.write(EV / 'scores.json', scores)
    print(time.ctime(), 'all complete', total)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cap', type=int, default=106)
    args = parser.parse_args()
    assert args.cap >= 1
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    main(args.cap)
