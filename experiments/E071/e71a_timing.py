"""Strong planner reference plus fixed-core interleaved latency replay."""
import os
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

import e71a_parallel as exp

def pinned_episode(task):
    core, episode = task
    os.sched_setaffinity(0, {core})
    exp.evaluate(episode)


if __name__=='__main__':
    exp.torch.set_num_threads(1)
    while not all((exp.OUT/(name+'_done.json')).exists() for name in ('sequence','budget','ctde')):
        time.sleep(30)
    missing_refs = [('planner', c, 'reference') for c in exp.CASES if not (exp.OUT/'reference/planner'/(c['case']+'.json')).exists()]
    if missing_refs:
        with ProcessPoolExecutor(min(len(missing_refs),len(os.sched_getaffinity(0)))) as pool:
            list(pool.map(exp.evaluate, missing_refs))
    # Fix seeds and models for timing before reading evaluation outcomes.
    models=['planner','goal',exp.ANCHOR,'large_80_600_71','small_80_1800_71','diff_80_600_71','dagger_80_600_71','ppo_16']
    cores=sorted(os.sched_getaffinity(0))
    cases=exp.CASES[::8]
    pending=[(tag,c,'timing') for c in cases for tag in models if not (exp.OUT/'timing'/tag/(c['case']+'.json')).exists()]
    if pending:
        if len(cores)<len(pending):
            for task in pending: pinned_episode((cores[0],task))
        else:
            exp.save(exp.OUT/'parallel_timing.json',dict(single_thread=True, assignments=[dict(model=t[0],case=t[1]['case'],cpu=core) for core,t in zip(cores,pending)]))
            with ProcessPoolExecutor(len(pending)) as pool:
                list(pool.map(pinned_episode,zip(cores,pending)))
    reference=[exp.read(exp.OUT/'reference/planner'/(c['case']+'.json')) for c in exp.CASES]
    result={}
    for tag in models:
        folder='reference' if tag=='planner' else 'eval'
        rows=[exp.read(exp.OUT/folder/tag/(c['case']+'.json')) for c in exp.CASES]
        timed=[exp.read(exp.OUT/'timing'/tag/(c['case']+'.json')) for c in cases]
        result[tag]=dict(double=sum(r['captures']==2 for r in rows),paired_vs_planner=exp.paired(rows,reference),
                         fixed_core_single_car_p95_ms=float(np.percentile(np.concatenate([r['latency'] for r in timed]),95)))
    exp.save(exp.OUT/'deployment_comparison.json',result)
