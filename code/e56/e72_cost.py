"""Paired controls and an equivalent batched implementation of forecast visibility."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from collections import Counter
import cProfile
import os
import time
import numpy as np
import e72_parallel as run

def visibility(boxes, origin, targets):
    # Same 32 uniformly spaced points used by LocalSnapshot.segment_safe.
    samples=np.linspace(np.broadcast_to(origin,targets.shape),targets,32)
    visible=~(np.abs(samples)>9.).any(axis=(0,2))
    if len(boxes):
        inside=(samples[:,:,None,:]>=boxes[None,None,:,:,0]) & (samples[:,:,None,:]<=boxes[None,None,:,:,1])
        visible &= ~inside.all(-1).any(axis=(0,2))
    return visible

class Batched(run.Planner):
    def __init__(self,boxes):
        super().__init__('full',boxes)
        self.cache={}

    def __call__(self,*args):
        self.cache.clear()
        return super().__call__(*args)

    def visible_from(self,local_map,origin,targets):
        key=(local_map,origin.tobytes(),targets.tobytes())
        if key not in self.cache:
            self.cache[key]=visibility(local_map.boxes, origin, targets)
        return self.cache[key]


def sanity():
    rng=np.random.default_rng(72)
    from solvers.e52_hmcts import LocalSnapshot
    for count in (0,1,12):
        local=object.__new__(LocalSnapshot)
        local.boxes=np.sort(rng.uniform(-8,8,(count,2,2)),axis=-1)
        for _ in range(10):
            origin=rng.uniform(-9,9,2)
            targets=rng.uniform(-10,10,(25,2))
            np.testing.assert_array_equal(visibility(local.boxes,origin,targets),[local.segment_safe(origin,t) for t in targets])


def evaluate(task):
    arm,c,folder=task
    path=run.OUT/folder/arm/(c['case']+'.json')
    if path.exists():return
    cfg=run.base.settings()
    if arm=='batched':
        p=Batched(run.read(run.Path(c['path']))['map'])
        cfg.update(team_planner=p,search_experiment=p.driver)
    else:
        cfg.pop('search_experiment')
        cfg.update(pursuer_structure='local',direct_policy=run.exp.Policy('small_80_1800_71'))
    tr=run.base.play(c,**cfg)
    reasons=Counter()
    times=[]
    for step in tr['logs']:
        for i,r in step['minco'].items():
            s=step['sensor_stats'][i]
            times.append(s['local_decision_ms']+s['message_ms']+r['executor_ms']+step['coordination'].get('agent_planning_ms',{}).get(i,0))
            if not r['feasible']:
                flags=[k for k,v in [('speed',r['max_speed']>1.125+1e-9),('accel',r['max_acceleration']>1.5+1e-9),('map',r['collision'] or r['endpoint_segment_collision'])] if v]
                reasons['+'.join(flags) or 'other']+=1
    run.save(path,dict(case=c['case'],seed=c['seed'],opponent=run.base.OUT.name,**run.base.geometry.outcome(tr),latency=times,reasons=dict(reasons)))


if __name__=='__main__':
    run.torch.set_num_threads(1)
    sanity()
    cs=run.read(run.OUT/'cases.json')
    profiler=cProfile.Profile()
    profiler.runcall(evaluate,('batched',run.base.VALID[0],'profile'))
    profiler.dump_stats(str(run.OUT/'batched.prof'))
    # Share the motion lane's cores once its fit and paired evaluations finish.
    while not (run.OUT/'motion_report.json').exists():time.sleep(15)
    with ProcessPoolExecutor(len(os.sched_getaffinity(0))) as pool:
        tasks=[(a,c,'eval') for c in cs for a in ('raw_long','batched')]
        for n,f in enumerate(as_completed([pool.submit(evaluate,t) for t in tasks]),1):
            f.result()
            run.save(run.OUT/'cost_status.json',dict(completed=n,total=len(tasks)))
    while not (run.OUT/'fixed_core.json').exists():time.sleep(15)
    os.sched_setaffinity(0,{int(os.environ['E72_TIMER_CPU'])})
    for c in cs[::8]:
        for a in ('raw_long','batched'):evaluate((a,c,'timing'))
    result={}
    for arm,ref in [('raw_long','motion_net'),('batched','full')]:
        rows=[run.read(run.OUT/'eval'/arm/(c['case']+'.json')) for c in cs]
        refs=[run.read(run.OUT/'eval'/ref/(c['case']+'.json')) for c in cs]
        times=np.concatenate([run.read(run.OUT/'timing'/arm/(c['case']+'.json'))['latency'] for c in cs[::8]])
        reasons=Counter()
        for r in rows:reasons.update(r['reasons'])
        result[arm]=dict(double=sum(r['captures']==2 for r in rows),paired=run.paired(rows,refs),
            matched_capture_times=sum((r['first'],r['double'])==(s['first'],s['double']) for r,s in zip(rows,refs)),
            p95_ms=float(np.percentile(times,95)),rejected=dict(reasons))
    run.save(run.OUT/'cost_report.json',result)
