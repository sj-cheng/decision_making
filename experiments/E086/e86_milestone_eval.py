"""Use the existing F/G paired evaluator with a separate output root per milestone."""
from functools import lru_cache
import sys
import os
import time
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

import e86_eval as ev
import e86_rl as rl

@lru_cache(None)
def checkpoint(g,s):
    folder = rl.folder(g,s)
    meta = ev.e.read(folder/f'{target}.json')
    k = meta['k']
    assert target <= meta['total'] < target+32*80
    assert ev.load(folder/f'{k}.pt')['total'] == meta['total']
    return k

def milestone_net(g,s):
    return rl.policy(g,s,checkpoint(g,s))

def ready(g):
    return all(checkpoint(g,s)>0 for s in ev.SEEDS)

if __name__=='__main__':
    target=int(sys.argv[1])
    assert target in (300000,1000000)
    arms = ['G1','G2'] if ev.IS_TITAN else ['F1','F2','F3','F8']
    assert ev.OUT==rl.OUT
    ev.OUT=ev.OUT/f'eval_{target}'
    ev.net=milestone_net
    ev.ready=ready
    workers=len(os.sched_getaffinity(0))
    for g in arms:
        print(time.ctime(),target,g,{s:checkpoint(g,s) for s in ev.SEEDS})
    print('output',ev.OUT,'workers',workers)
    with ev.ProcessPoolExecutor(workers) as pool:
        ev.run(pool,arms,workers)
    for g in arms:
        assert ev.e.read(ev.OUT/'results'/f'{g}.done.json')['n']==600
    print(time.ctime(),'complete',target,arms)
