"""Resume only pending single-core E73 timing games, one physical core per game."""
import os
import fcntl
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

import e73_phase as ex

def task(spec):
    cpu,arm,case=spec
    os.sched_setaffinity(0,{cpu})
    ex.episode((arm,case,'timing'))

if __name__=='__main__':
    ex.torch.set_num_threads(1)
    lock=(ex.OUT/'driver.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cases={c['case']:c for c in ex.read(ex.OUT/'cases.json')}
    names=ex.read(ex.OUT/'protocol.json')['timing_cases']
    specs=[]
    cores=[]
    seen=set()
    for cpu in sorted(os.sched_getaffinity(0)):
        siblings=(ex.Path(f'/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list')).read_text()
        if siblings not in seen:
            cores.append(cpu)
            seen.add(siblings)
    for i,n in enumerate(names):
        for j in range(len(ex.ARMS)):
            arm=ex.ARMS[(i+j)%len(ex.ARMS)]
            if not (ex.OUT/'timing'/arm/(n+'.json')).exists():
                specs.append((cores[len(specs)%len(cores)],arm,cases[n]))
    total=len(names)*len(ex.ARMS)
    ex.save(ex.OUT/'timing_reschedule.json',dict(reused=total-len(specs),assignments=[(cpu,a,c['case']) for cpu,a,c in specs]))
    if specs:
        with ProcessPoolExecutor(min(len(cores),len(specs))) as pool:
            for i,f in enumerate(as_completed([pool.submit(task,s) for s in specs]),1):
                f.result()
                ex.save(ex.OUT/'status.json',dict(stage='timing',completed=total-len(specs)+i,total=total))
    results=ex.read(ex.OUT/'outcomes.json')
    for a in ex.ARMS:
        logs=[ex.read(ex.OUT/'timing'/a/(n+'.json'))['latency'] for n in names]
        vals=np.concatenate([np.asarray(v) for row in logs for v in row.values()])
        results[a].update(single_agent_p95_ms=float(np.percentile(vals,95)),single_agent_mean_ms=float(vals.mean()))
    ex.save(ex.OUT/'report.json',results)
    ex.save(ex.OUT/'status.json',dict(stage='complete',eval=576,timing=total))
