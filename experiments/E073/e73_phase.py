"""E73: confirm budgeted planning and test a deployable second-capture handoff."""
import fcntl
import json
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
import sys

_REPO = Path(__file__).resolve().parents[2]
sys.path[1:1] = [str(_REPO / folder) for folder in ("code/legacy_runs", "experiments/E062", "experiments/E072")]

import e72_parallel as prior
from e72_cost import Batched, sanity
from e62_followup import _legal
from e59_search import paired, read, save

base = prior.base
from experiment_paths import output as experiment_output

OUT = experiment_output("E073")
ARMS = ('full', 'first12', 'rank12', 'student', 'after_rank12', 'after_student_menu')


def make_cases():
    path = OUT / 'cases.json'
    if path.exists():
        return read(path)
    sources = read(prior.OUT / 'cases.json')
    rng = np.random.default_rng(73001)
    cases = []
    for i in range(96):
        world = read(Path(sources[i % len(sources)]['path']))
        points = []
        while len(points) < 4:
            point = rng.uniform(-8.7, 8.7, 2)
            if _legal(point, np.asarray(world['map'])) and all(
                np.linalg.norm(point-q) >= (3 if j < 2 <= len(points) else 2)
                for j, q in enumerate(points)
            ):
                points.append(point)
        name = f'e73_{i:03}'
        file = OUT / 'worlds' / (name+'.json')
        world['worlds'][0]['initial'][:8] = np.ravel(points).tolist()
        save(file,world)
        cases.append(dict(case=name,path=str(file),seed=int(rng.integers(2**30))))
    save(path,cases)
    return cases


class Planner(Batched):
    def __init__(self, arm, boxes):
        mode = 'rank12' if arm == 'after_rank12' else arm
        prior.Planner.__init__(self, mode if mode in prior.PLANNERS else 'full', boxes)
        self.cache = {}
        self.variant = arm
        self.student = prior.Student('student') if arm in ARMS[3:] else None
        self.changed = False
        self.empty_menus = 0

    @torch.inference_mode()
    def expand_student(self, node, ctrl):
        # Use the four actual student actions including their duration and terminal condition.
        obs = node.obs
        sequence = self.memory[obs.agent_id].sequence(obs.cycle)
        d,t,through,_ = self.student.model(torch.from_numpy(sequence)[None])
        for delta, duration, flag in zip(d[0].numpy(),t[0].numpy(),through[0].numpy()):
            end = obs.pose + delta
            track = prior.motion.evaluate_minco_endpoint(obs.pose,end,duration=float(duration),
                start_velocity=obs.velocity,start_acceleration=obs.acceleration,
                max_speed=ctrl.max_speed,max_acceleration=ctrl.max_acceleration,proxy=obs.local_map,
                continuous_speed=ctrl.shared_speed,continuous_acceleration=ctrl.continuous_acceleration,
                pass_through=bool(flag >= 0))
            ctrl.evaluations += 1
            if not (track['feasible'] and obs.local_map.path_safe(track['positions']) and ctrl._can_brake(obs.local_map,track)):
                continue
            for field in ('positions','velocities','accelerations'):
                vec = track[field]
                if len(vec) <= ctrl.midpoint:
                    track[field] = np.concatenate([vec,np.repeat(vec[-1:],ctrl.midpoint+1-len(vec),axis=0)])
            future = ctrl._imagined(obs, track['positions'][ctrl.midpoint], track)
            node.children.append(base.Node(future,depth=1,parent=node,endpoint=end,option=0,
                reward=ctrl._reward(obs,future,0,end),duration=float(duration),pass_through=bool(flag>=0)))
        if not node.children:
            self.empty_menus += 1
        node.expanded = True

    def __call__(self, observations, controllers, world):
        captured = self.driver.current_captured
        if self.student is not None and (not captured or self.variant == 'student'):
            # Keep causal track history warm; do not run a shadow teacher search.
            plans, elapsed = {}, {}
            for i,o in observations.items():
                start = time.perf_counter()
                scan = base.raycast_scan(o.pose,self.sensor_boxes,stamp=float(o.cycle),num_rays=256,max_range=10.)
                plans[i] = self.student.act(o,scan,captured)
                self.memory[i] = self.student.memory[i]
                elapsed[str(i)] = (time.perf_counter()-start)*1000
            return plans, dict(agent_planning_ms=elapsed,stage='student')
        if self.variant=='after_student_menu' and not self.changed:
            for ctrl in controllers.values():
                ctrl._expand = lambda node,deadline,ctrl=ctrl: self.expand_student(node,ctrl)
            self.changed = True
        plans,stats = super().__call__(observations,controllers,world)
        stats['stage'] = 'teacher'
        return plans,stats


def episode(task):
    arm,c,folder = task
    dest = OUT/folder/arm/(c['case']+'.json')
    if dest.exists():
        return
    planner = Planner(arm,read(Path(c['path']))['map'])
    cfg = base.settings()
    cfg.update(team_planner=planner,search_experiment=planner.driver)
    tr = base.play(c,**cfg)
    times = {'student':[],'teacher':[]}
    bad = 0
    for step in tr['logs']:
        co = step['coordination']
        for i,r in step['minco'].items():
            sensor = step['sensor_stats'][i]
            times[co['stage']].append(sensor['local_decision_ms']+sensor['message_ms']+
                co['agent_planning_ms'][i]+r['executor_ms'])
            bad += int(not r['feasible'])
    save(dest,dict(case=c['case'],seed=c['seed'],opponent=base.OUT.name,**base.geometry.outcome(tr),
         first_event=tr['captures'][:1],latency=times,bad=bad,empty_menus=planner.empty_menus))


def time_case(task):
    core,c,offset = task
    os.sched_setaffinity(0,{core})
    for arm in ARMS[offset:]+ARMS[:offset]:
        episode((arm,c,'timing'))


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'driver.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        sanity()
        cases = make_cases()
        # One case per layout, same core and sequential arm comparison for that case.
        layouts = {}
        for c in cases:
            layouts.setdefault(json.dumps(read(Path(c['path']))['map']),c)
        timed = list(layouts.values())
        cores = sorted(os.sched_getaffinity(0))
        save(OUT/'protocol.json',dict(arms=ARMS,spawn_seed=73001,n=len(cases),
             primary_pair=['rank12','first12'],handoff_trigger='first public capture, all remaining times',
             student_source='E69/E70 frozen reachable policy; hand-written goal order',
             visibility='same 32-sample batched visibility in all teacher arms',
             timing_cases=[c['case'] for c in timed],timing_cores=cores[:len(timed)]))
        tasks=[(arm,c,'eval') for i,c in enumerate(cases) for arm in ARMS[i%6:]+ARMS[:i%6]]
        with ProcessPoolExecutor(min(92,len(cores))) as pool:
            fs=[pool.submit(episode,t) for t in tasks]
            for n,f in enumerate(as_completed(fs),1):
                f.result()
                save(OUT/'status.json',dict(stage='eval',completed=n,total=len(fs)))
        rows={a:[read(OUT/'eval'/a/(c['case']+'.json')) for c in cases] for a in ARMS}
        refs={'full':'full','first12':'full','rank12':'first12','student':'student',
              'after_rank12':'student','after_student_menu':'student'}
        results={}
        for a,rs in rows.items():
            eligible=[r for r in rs if r['captures'] and r['first']<=40]
            if a.startswith('after'):
                assert all(r['first_event']==s['first_event'] for r,s in zip(rs,rows['student']))
            results[a]=dict(double=sum(r['captures']==2 for r in rs),first=sum(r['captures']>0 for r in rs),
                eligible=len(eligible),early_converted=sum(r['captures']==2 for r in eligible),reference=refs[a],
                paired=paired(rs,rows[refs[a]]),collisions=sum(r['collisions'] for r in rs),
                empty_menus=sum(r['empty_menus'] for r in rs))
        save(OUT/'outcomes.json',results)
        with ProcessPoolExecutor(len(timed)) as pool:
            list(pool.map(time_case,[(cores[i],c,i%len(ARMS)) for i,c in enumerate(timed)]))
        for a in ARMS:
            logs=[read(OUT/'timing'/a/(c['case']+'.json'))['latency'] for c in timed]
            values=np.concatenate([np.asarray(v) for row in logs for v in row.values()])
            results[a]['single_agent_p95_ms']=float(np.percentile(values,95))
            results[a]['single_agent_mean_ms']=float(values.mean())
        save(OUT/'report.json',results)
        save(OUT/'status.json',dict(stage='complete',eval=len(tasks),timing=len(timed)*len(ARMS)))


if __name__=='__main__':
    torch.set_num_threads(1)
    run()
