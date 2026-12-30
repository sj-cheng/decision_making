"""Host-local E84 scheduler. One worker per permitted CPU; reclaim slots between games."""
import argparse
from collections import deque
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
import json
import os
from pathlib import Path
import time
import traceback

class Lane:
    """submit() interface used by the original train and evaluation loops."""
    def __init__(self, weight):
        self.weight = weight
        self.waiting = deque()
        self.busy = 0

    def submit(self, fn, *args):
        future = Future()
        self.waiting.append((future, fn, args))
        return future

def dispatch(lanes, pool, running, limit):
    for work in list(running):
        if not work.done():
            continue
        lane, result = running.pop(work)
        lane.busy -= 1
        try:
            result.set_result(work.result())
        except Exception as exc:
            result.set_exception(exc)
    while len(running) < limit:
        # Weighted sharing only when multiple queues have ready games.
        ready = [v for v in lanes.values() if v.waiting]
        if not ready:
            break
        lane = min(ready, key=lambda v: (v.busy + 1) / v.weight)
        result, fn, args = lane.waiting.popleft()
        running[pool.submit(fn, *args)] = lane, result
        lane.busy += 1

def cpu_sample(mask):
    idle = total = 0
    for line in Path('/proc/stat').read_text().splitlines():
        key, *fields = line.split()
        if key.startswith('cpu') and key[3:].isdigit() and int(key[3:]) in mask:
            ticks = list(map(int, fields[:8]))
            total += sum(ticks)
            idle += ticks[3]
    return idle, total

def old_pool(pid):
    """During a one-time handover, account for workers still draining their jobs."""
    proc = Path('/proc') / str(pid)
    try:
        if (proc/'stat').read_text().rsplit(')', 1)[1].split()[0] in ('Z', 'X'):
            return None
    except (FileNotFoundError, ProcessLookupError):
        return None
    active = 0
    for path in proc.glob('task/*/children'):
        try:
            children = path.read_text().split()
        except (ProcessLookupError, FileNotFoundError):
            continue
        for child in children:
            try:
                wait = (Path('/proc')/child/'wchan').read_text()
                active += not wait.startswith(('pipe_read', 'futex'))
            except (ProcessLookupError, FileNotFoundError):
                pass
    return active

def supervise(pool, mask, weights, legacy, run, status):
    lanes = {k: Lane(w) for k,w in weights.items()}
    pending = set(lanes)
    tasks, running = {}, {}
    last = cpu_sample(mask)
    last_check = last_report = 0
    errors = []
    with ThreadPoolExecutor(len(lanes)) as controllers:
        while pending or tasks or running:
            now = time.monotonic()
            if now - last_check >= 5:
                current = cpu_sample(mask)
                idle = round(len(mask)*(current[0]-last[0])/max(1,current[1]-last[1]), 1)
                last, last_check = current, now
                counts = {pid:old_pool(pid) for pid in legacy}
                legacy = {pid:key for pid,key in legacy.items() if counts[pid] is not None}
                reserved = sum(counts[pid] for pid in legacy)
                limit = max(0, len(mask) - reserved)
                for key in sorted(pending - set(legacy.values())):
                    print(time.ctime(), 'start', key)
                    tasks[key] = controllers.submit(run, key, lanes[key])
                    pending.remove(key)
                info = dict(time=time.ctime(), capacity=len(mask), idle=idle, draining=legacy,
                            old_active=reserved, errors=errors,
                            active={k:v.busy for k,v in lanes.items()},
                            queued={k:len(v.waiting) for k,v in lanes.items()})
                tmp = status.with_suffix('.tmp')
                tmp.write_text(json.dumps(info, indent=2))
                tmp.replace(status)
                if now-last_report >= 60:
                    print('CPU', info)
                    last_report = now
            dispatch(lanes, pool, running, limit)
            for key in list(tasks):
                if tasks[key].done():
                    try:
                        tasks.pop(key).result()
                        print(time.ctime(), 'finished', key)
                    except Exception:
                        errors.append(key)
                        traceback.print_exc()
            time.sleep(.5)
    if errors:
        raise RuntimeError(errors)
    print(time.ctime(), 'all queues complete')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--drain', nargs='*', default=[], metavar='LANE=PID')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    for key in ('OPENBLAS','OMP','MKL','NUMBA','NUMEXPR'):
        os.environ[key+'_NUM_THREADS'] = '1'
    os.environ['DM_SIM_SCRATCH'] = '/dev/shm'
    os.chdir(Path(__file__).resolve().parents[2] / "code/legacy_runs")
    import e84_eval as ev
    import e84_train as tr
    weights = dict(G=34, eval=22) if ev.IS_TITAN else dict(A=40,C=20,D=22,eval=14)
    groups = dict(A=['A'], C=['C1','C2','C3','C4'], D=['D1','D2','D3','D4'], G=['G1','G2','G3'])
    mask = os.sched_getaffinity(0) & set(range(sum(weights.values())))
    os.sched_setaffinity(0, mask)
    legacy = {}
    for spec in args.drain:
        tag, pid = spec.split('=')
        if tag not in weights:
            parser.error(spec)
        legacy[int(pid)] = tag
    def run(key, lane):
        if key == 'eval':
            ev.evaluate_queue(lane)
        else:
            tr.train(groups[key], pool=lane)
    ev.verify()
    print(ev.OUT, weights, len(mask), 'CPUs', legacy)
    if args.check:
        return
    with ev.lock('elastic'), ProcessPoolExecutor(len(mask)) as pool:
        # Fork before controller threads, CUDA updates or experiment locks.
        pool.submit(os.getpid).result()
        supervise(pool, mask, weights, legacy, run, ev.OUT/'logs/elastic.json')

if __name__ == '__main__':
    main()
