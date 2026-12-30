"""Regulate only this run's CPU-bound process pools using host-wide load."""
import math, os, signal, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FULL = sorted(os.sched_getaffinity(0))
N = len(FULL)
STEP = 4
def usage():
    with open('/proc/stat') as f:
        t = list(map(int, f.readline().split()[1:9]))
    return sum(t), t[3]+t[4]

def pools():
    result=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit(): continue
        try:
            if p.stat().st_uid != os.getuid(): continue
            cmd=(p/'cmdline').read_bytes().split(b'\0')
            if len(cmd)<4 or cmd[1]!=b'-u' or cmd[2] not in (b'e87_r_collect.py',b'e87_r_eval.py'): continue
            if (p/'cwd').resolve()==ROOT: result.append(int(p.name))
        except OSError: pass
    return result

def apply(ids,limit):
    # Evenly spread omitted logical CPUs across the upper SMT siblings.
    if limit < 1:
        raise ValueError('expected a positive CPU limit')
    mask=set(FULL)
    if limit<N:
        remove=N-limit
        # For small pools omit all upper siblings, then physical cores.
        span=max(remove,N//2)
        for k in range(remove):
            mask.remove(FULL[N-1-k*span//remove])
    for pid in ids:
        try:
            if os.sched_getaffinity(pid)!=mask:
                os.sched_setaffinity(pid,mask)
        except ProcessLookupError: pass

def stop(*args):
    raise SystemExit

def run():
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGHUP,stop)
    limit=N
    before=usage()
    try:
        while True:
            time.sleep(STEP)
            now=usage()
            busy=100*(1-(now[1]-before[1])/(now[0]-before[0]))
            before=now
            ids=pools()
            if not ids: break
            if busy>97.25:
                limit=max((N+1)//2,min(limit,len(ids))-math.ceil((busy-96.5)*N/100))
            elif busy<95.5:
                limit=min(N,limit+max(1,round((96.5-busy)*N/100)))
            apply(ids,limit)
            print(time.strftime('%F %T'),f'host={busy:.2f}% mask={limit}/{N} pool_processes={len(ids)}')
    finally:
        apply(pools(),N)

if __name__=='__main__': run()
