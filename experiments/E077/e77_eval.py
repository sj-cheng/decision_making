"""Predeclared E77 local methods and two same-map baselines, each on 200 starts."""
import os
from concurrent.futures import ProcessPoolExecutor
from time import sleep
import numpy as np
import torch
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

import e77_actor as a
import e77_motion as m
e=a.e


def evaluate(job):
    split,tag,c=job
    dest=a.OUT/split/'results'/tag/(c['case']+'.json')
    if dest.exists():
        e.b.paired_record(dest,c)
        return
    torch.manual_seed(c['seed'])
    if tag in ('set8','reuse8'):
        p=e.b.Planner((tag[:-1],8,e.b.SEED),c)
    elif tag in m.TAGS:
        p=m.Policy(tag)
    else:
        p=a.Actor(c,tag)
    tr=e.simulate(c,p,direct=tag in m.TAGS)
    latency=[s['sensor_stats'][i]['local_decision_ms']+s['sensor_stats'][i]['message_ms']+
             s['coordination'].get('agent_planning_ms',{}).get(i,0.)+motion['executor_ms']
             for s in tr['logs'] for i,motion in s['minco'].items()]
    assert len(latency)>0 and np.isfinite(latency).all()
    e.save(dest,dict(case=c['case'],layout=c['layout'],seed=c['seed'],opponent=e.b.OUT.name,
                     **e.base.geometry.outcome(tr),latency=latency))


def wave(pool,split,tags):
    cs=e.read(a.OUT/split/'cases.json')
    assert len(cs)==200
    jobs=[(split,tags[(i+j)%len(tags)],c) for i,c in enumerate(cs) for j in range(len(tags))]
    for _ in pool.map(evaluate,jobs):pass
    for tag in tags:
        rows=[e.b.paired_record(a.OUT/split/'results'/tag/(c['case']+'.json'),c) for c in cs]
        ref=[e.b.paired_record(a.OUT/split/'results/set8'/(c['case']+'.json'),c) for c in cs]
        e.save(a.OUT/split/'reports'/(tag+'.json'),dict(episodes=len(rows),
               double=sum(r['captures']==2 for r in rows),first=sum(r['captures']>0 for r in rows),
               paired=e.a.paired(rows,ref),p95_ms=float(np.percentile(np.concatenate([r['latency'] for r in rows]),95))))


if __name__=='__main__':
    torch.set_num_threads(1)
    actors=[f'{k}_{s}' for k in a.KINDS for s in a.SEEDS]
    refined=[f'refine_{k}_{s}' for k in ('il','ppo') for s in a.SEEDS]
    with ProcessPoolExecutor(len(os.sched_getaffinity(0))) as pool:
        for tags,markers in [(['set8','reuse8',*actors], [a.OUT/'actor/fits'/(t+'.json') for t in actors]),
                             (m.TAGS,[m.OUT/'fits'/(t+'.json') for t in m.TAGS]),
                             (refined,[a.OUT/'refine'/f'done_{s}.json' for s in a.SEEDS])]:
            while not all(p.exists() for p in markers):sleep(10)
            for split in ('development','blind'):wave(pool,split,tags)
