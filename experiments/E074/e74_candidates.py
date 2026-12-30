"""E74: matched budget, sensor reuse, and complementary learned proposals."""
import fcntl
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
import sys

_REPO = Path(__file__).resolve().parents[2]
sys.path[1:1] = [str(_REPO / folder) for folder in ("code/legacy_runs", "experiments/E073")]

import e73_phase as old
from network_search_positions import Setup

base = old.base
from experiment_paths import output as experiment_output

OUT = experiment_output("E074/main")
ARMS = ('original','reuse','rank','ambiguous','random_gate','student_point','side_point')


def cases():
    path = OUT/'cases.json'
    if path.exists():
        return old.read(path)
    rng = np.random.default_rng(74001)
    result = []
    for i,c in enumerate(old.read(old.OUT/'cases.json')):
        world = old.read(Path(c['path']))
        points = []
        while len(points)<4:
            p=rng.uniform(-8.7,8.7,2)
            if old._legal(p,np.asarray(world['map'])) and all(np.linalg.norm(p-q)>=(3 if j<2<=len(points) else 2) for j,q in enumerate(points)):
                points.append(p)
        name=f'e74_{i:03}'
        file=OUT/'worlds'/(name+'.json')
        world['worlds'][0]['initial'][:8]=np.ravel(points).tolist()
        old.save(file,world)
        result.append(dict(case=name,path=str(file),seed=int(rng.integers(2**30))))
    old.save(path,result)
    return result


class Planner(old.Planner):
    def __init__(self,arm,boxes,seed,rate):
        super().__init__('full',boxes)
        self.method=arm
        self.first=Setup('first3')
        self.ranker=Setup('rank3') if arm in ('ambiguous','random_gate','rank') else None
        self.generator=old.prior.Student('student').model if arm=='student_point' else None
        self.counts=Counter()
        self.rate=rate
        self.rng=np.random.default_rng(seed+74000)

    def observation_scan(self,obs):
        if self.method=='original':
            return super().observation_scan(obs)
        return obs.lidar_scan

    @torch.inference_mode()
    def select(self,obs,pools):
        self.counts['calls']+=1
        tracks=obs.belief.tracks
        points=obs.belief.particles
        # Ask for learned ranking when a remembered target is behind mapped obstacles
        # or the most recent local/shared measurement is stale.
        ambiguous=False
        if self.method=='ambiguous' and len(points):
            nearest=points[np.argmin(np.linalg.norm(points-obs.pose,axis=1))]
            ambiguous=(all(obs.cycle-t.timestamp>=1 for t in tracks.values())
                       or not obs.local_map.segment_safe(obs.pose,nearest))
        use=(self.method=='rank' or ambiguous or
             (self.method=='random_gate' and self.rng.random()<self.rate))
        if use:
            self.counts['rank_calls']+=1
            return self.ranker.shortlist(obs,pools)
        chosen=self.first.shortlist(obs,pools)
        if self.method not in ('student_point','side_point') or not len(points):
            return chosen
        result=[]
        for option,pts in chosen:
            if option==0 and len(pts)>=2:
                if self.method=='student_point':
                    sequence=self.memory[obs.agent_id].sequence(obs.cycle)
                    d,_,_,scores=self.generator(torch.from_numpy(sequence)[None])
                    candidate=obs.pose+d[0,scores[0].argmax()].numpy()
                else:
                    delta=points[np.argmin(np.linalg.norm(points-obs.pose,axis=1))]-obs.pose
                    side=np.array([-delta[1],delta[0]])/max(np.linalg.norm(delta),1e-8)
                    candidate=obs.pose+.8*side*(1 if obs.agent_id==0 else -1)
                # Replace one slot before MINCO; both sources use the planner duration.
                pts=[pts[0],candidate,*pts[2:]]
                self.counts['replaced']+=1
            result.append((option,pts))
        return result

    def __call__(self,obs,ctrls,world):
        for ctrl in ctrls.values():
            ctrl.high_simulations=12
            ctrl.candidate_shortlist=self.select
        return super().__call__(obs,ctrls,world)


def episode(task):
    arm,c,folder,rate=task
    dest=OUT/folder/arm/(c['case']+'.json')
    if dest.exists():return
    p=Planner(arm,old.read(Path(c['path']))['map'],c['seed'],rate)
    cfg=base.settings()
    cfg.update(team_planner=p,search_experiment=p.driver)
    tr=base.play(c,**cfg)
    lat=[]
    for step in tr['logs']:
        for i,r in step['minco'].items():
            sensor=step['sensor_stats'][i]
            lat.append(sensor['local_decision_ms']+sensor['message_ms']+
                       step['coordination']['agent_planning_ms'][i]+r['executor_ms'])
    old.save(dest,dict(case=c['case'],seed=c['seed'],opponent=base.OUT.name,
                       **base.geometry.outcome(tr),counts=dict(p.counts),latency=lat))


def timing(task):
    cpu,c,index,rate=task
    os.sched_setaffinity(0,{cpu})
    for arm in ARMS[index:]+ARMS[:index]:
        episode((arm,c,'timing',rate))


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'driver.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cs=cases()
    cores=sorted(os.sched_getaffinity(0))
    calibration=base.VALID[:8]
    refs={'original':'original','reuse':'original','rank':'reuse','ambiguous':'random_gate',
          'random_gate':'reuse','student_point':'side_point','side_point':'reuse'}
    old.save(OUT/'protocol.json',dict(arms=ARMS,primary_pairs=refs,new_spawns=len(cs),budget=12,
             maps='existing layouts',calibration=[c['case'] for c in calibration],
             timing='one physical core per layout, serial interleaved arms within layout',
             proposal='replace second chase slot before checks, planner duration and terminal rules'))
    with ProcessPoolExecutor(min(92,len(cores))) as pool:
        calib=[pool.submit(episode,('ambiguous',c,'calibration',0)) for c in calibration]
        tasks=[(arm,c,'eval',0) for i,c in enumerate(cs) for arm in ARMS[i%7:]+ARMS[:i%7] if arm!='random_gate']
        futures=[pool.submit(episode,t) for t in tasks]
        for f in as_completed(calib):f.result()
        counts=Counter()
        for c in calibration:counts.update(old.read(OUT/'calibration/ambiguous'/(c['case']+'.json'))['counts'])
        rate=counts['rank_calls']/counts['calls']
        old.save(OUT/'gate_rate.json',dict(rate=rate,counts=dict(counts)))
        futures.extend(pool.submit(episode,('random_gate',c,'eval',rate)) for c in cs)
        for i,f in enumerate(as_completed(futures),1):
            f.result()
            old.save(OUT/'status.json',dict(stage='eval',done=i,total=len(futures)))
    rows={a:[old.read(OUT/'eval'/a/(c['case']+'.json')) for c in cs] for a in ARMS}
    summary={}
    for a,rs in rows.items():
        counts=Counter()
        for r in rs:counts.update(r['counts'])
        summary[a]=dict(double=sum(r['captures']==2 for r in rs),first=sum(r['captures']>0 for r in rs),
                        collisions=sum(r['collisions'] for r in rs),counts=dict(counts),reference=refs[a],
                        paired=old.paired(rs,rows[refs[a]]),vs_reuse=old.paired(rs,rows['reuse']))
    summary['reuse']['identical_capture_times']=sum((a['first'],a['double'],a['captures'])==(b['first'],b['double'],b['captures'])
                                                     for a,b in zip(rows['original'],rows['reuse']))
    old.save(OUT/'outcomes.json',summary)
    layouts={}
    for c in cs:layouts.setdefault(str(old.read(Path(c['path']))['map']),c)
    with ProcessPoolExecutor(len(layouts)) as pool:
        list(pool.map(timing,[(cores[i],c,i%len(ARMS),rate) for i,c in enumerate(layouts.values())]))
    for a in ARMS:
        times=np.concatenate([old.read(OUT/'timing'/a/(c['case']+'.json'))['latency'] for c in layouts.values()])
        summary[a].update(mean_ms=float(times.mean()),p95_ms=float(np.percentile(times,95)))
    old.save(OUT/'report.json',summary)
    old.save(OUT/'status.json',dict(stage='complete',eval=len(cs)*len(ARMS),timing=len(layouts)*len(ARMS)))


if __name__=='__main__':
    torch.set_num_threads(1)
    run()
