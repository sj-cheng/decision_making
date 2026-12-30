"""Run the next paired tests using spare CPU slots in the E85 allocations."""
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
sys.path[1:1] = [str(_REPO / folder) for folder in ("code/legacy_runs", "experiments/E084")]

from e85_data import OUT,SEEDS,IS_TITAN,verify,lock,e,os,time,cases,sys,ProcessPoolExecutor
from e85_live import episode,result
from concurrent.futures import wait, FIRST_COMPLETED
import traceback
from pathlib import Path

def preflight(tags):
    with ProcessPoolExecutor(min(9,len(tags)*3)) as pool:
        checks=[(g,s,pool.submit(episode,(g,s,cases('valid')[0],4))) for g in tags for s in SEEDS]
        for g,s,f in checks:print(time.ctime(),'checked',g,s,f.result())

# This dispatch pool has lower scheduling priority. Only running processes in
# the original queues count as occupied slots at the rollout/update barrier.
from collections import deque
from e84_elastic import old_pool

FIRST=('H2','B5','plain','C4','F1','F3')
def reserved():
    total=0
    for path in Path('/proc').glob('[0-9]*'):
        try:
            if path.stat().st_uid!=os.getuid():continue
            cmd=(path/'cmdline').read_bytes().split(b'\0')
            if len(cmd) < 3 or cmd[2] not in (
                b'e85_data.py', b'e85_rl.py', b'e85_eval.py', b'../../experiments/E085/e85_rl.py'
            ):
                continue
            if os.getsid(int(path.name))!=int(path.name):continue
            total+=old_pool(int(path.name)) or 0
        except (OSError,ValueError):continue
    return total

def background():
    os.nice(6)

def existing(g,s,c):
    p=result(g,s,c)
    if not p.is_file():return False
    row=e.read(p)
    assert row['arm']==f'{g}_{s}' and row['case']==c['case'] and len(row['latency'])==2*row['cycles']
    return True

def dispatch(pool):
    cpu=len(os.sched_getaffinity(0))
    assert set(os.sched_getaffinity(0))==set(range(94))
    test=cases('test')
    running={}
    queues={}
    finished=set()
    failed=set()
    count={}
    def add(g):
        for s in SEEDS:result(g,s,test[0]).parent.mkdir(parents=True,exist_ok=True)
        pending=deque((g,s,c,80) for c in test for s in SEEDS if not existing(g,s,c))
        queues[g]=pending
        count[g]=len(test)*len(SEEDS)-len(pending)
        print(time.ctime(),'ready',g,len(pending))
    for g in FIRST:add(g)
    later=['E1','E2','E3','A2','A4','A5','A6','A3']
    last=0
    while queues or later or running:
        for f in list(running):
            if not f.done():continue
            g=running.pop(f)
            try:
                f.result()
                count[g]+=1
            except Exception:
                print('holding failed group',g,flush=True)
                traceback.print_exc()
                failed.add(g)
                queues.pop(g,None)
        for g in list(queues):
            if not queues[g] and g not in running.values():
                assert count[g]==len(test)*len(SEEDS)
                assert all(existing(g,s,c) for s in SEEDS for c in test)
                e.save(OUT/'results'/f'{g}.done.json',dict(n=count[g]))
                del queues[g]
                finished.add(g)
        for g in list(later):
            if not all((OUT/g/(f'{s}/ready.json' if g.startswith('E') else f'{s}.done.json')).exists() for s in SEEDS):continue
            later.remove(g)
            try:
                for s in SEEDS:pool.submit(episode,(g,s,cases('valid')[0],4)).result()
                add(g)
            except Exception:
                traceback.print_exc()
                failed.add(g)
        used=reserved()
        limit=max(6,cpu-used)
        while len(running)<limit:
            ready=[g for g,q in queues.items() if q]
            if not ready:break
            g=min(ready,key=lambda a:count[a]+list(running.values()).count(a))
            running[pool.submit(episode,queues[g].popleft())]=g
        if time.monotonic()-last>45:
            last=time.monotonic()
            print(time.ctime(),'primary workers',used,'low priority',len(running),'done',count,'failed',sorted(failed),'waiting',later)
        if running:wait(running,timeout=5,return_when=FIRST_COMPLETED)
        elif later:time.sleep(60)
    assert not failed,failed

if __name__=='__main__':
    verify()
    assert not IS_TITAN
    if sys.argv[1:]==['run']:
        with lock('live-dispatch'),ProcessPoolExecutor(94,initializer=background) as pool:dispatch(pool)
    else:preflight(sys.argv[1:])
