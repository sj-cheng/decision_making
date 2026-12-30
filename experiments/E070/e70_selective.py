"""Paired selective forecasting and goal-directed selection of feasible student proposals."""
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import torch
import sys

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

import e69_reacquisition as last
from e59_search import read,save,paired

prev=last.prev
from experiment_paths import output as experiment_output

OUT = experiment_output("E070")
ARMS=('forecast','stale_forecast','checked','goal_checked')


class Selective(prev.ForecastPlanner):
    def __init__(self,boxes):
        super().__init__('forecast',boxes)
        self.network_calls=0
        self.fresh_calls=0

    def forecast(self,memory,obs,tid):
        position,velocity,stamp=memory.tracks[tid]
        if obs.cycle-stamp < .5:
            self.fresh_calls+=1
            points=position+(obs.cycle-stamp+prev.HORIZONS[:,None])*velocity
            return (np.clip(points,-9,9)-obs.pose)[None],np.ones(1),obs.cycle-stamp
        self.network_calls+=1
        return super().forecast(memory,obs,tid)


class GoalStudent(last.Student):
    def candidate_order(self,obs,delta,duration,logits):
        tracks=list(obs.belief.tracks.values())
        if not tracks:
            return super().candidate_order(obs,delta,duration,logits)
        targets=np.stack([np.clip(t.position+(obs.cycle-t.timestamp+1)*t.velocity,-9,9) for t in tracks])
        # Rank by progress toward the nearest predicted target after one execution interval.
        # Only the order changes. The existing student's MINCO checks still select the action.
        points=obs.pose+delta*np.minimum(1.,1./duration[:,None])
        distance=np.linalg.norm(points[:,None]-targets,axis=2).min(axis=1)
        return np.lexsort((-logits,distance))


def episode(task):
    arm,case=task
    path=OUT/'eval'/arm/(case['case']+'.json')
    if path.exists():return
    cfg=prev.settings()
    if arm in ARMS[:2]:
        boxes=read(Path(case['path']))['map']
        policy=Selective(boxes) if arm=='stale_forecast' else prev.ForecastPlanner('forecast',boxes)
        cfg.update(team_planner=policy,search_experiment=policy.driver)
    else:
        policy=(GoalStudent if arm=='goal_checked' else last.Student)(True)
        cfg.update(pursuer_structure='local',direct_policy=policy)
        cfg.pop('search_experiment')
    trace=prev.play(case,**cfg)
    records=[r for l in trace['logs'] for r in l['minco'].values()]
    save(path,dict(case=case['case'],seed=case['seed'],opponent=prev.OUT.name,**prev.geometry.outcome(trace),
        decisions=len(records),bad=sum(not r['feasible'] for r in records),recovery=last.recovery(trace),
        fresh=getattr(policy,'fresh_calls',0),network=getattr(policy,'network_calls',0),
        team_ms=[l['coordination']['team_decision_ms'] for l in trace['logs']]))


def run():
    torch.set_num_threads(1)
    cases=read(last.CASES)
    tasks=[(arm,c) for i,c in enumerate(cases) for arm in ARMS[i%4:]+ARMS[:i%4]]
    save(OUT/'protocol.json',dict(arms=ARMS,cases=str(last.CASES),episodes=len(tasks),
        primary=['paired double capture','team decision P95 under concurrent evaluation'],
        opponent=prev.OUT.name,student_weights=str(last.OUT/'best.pt')))
    with ProcessPoolExecutor(min(92,len(os.sched_getaffinity(0)))) as pool:
        for n,f in enumerate(as_completed([pool.submit(episode,t) for t in tasks]),1):
            f.result()
            save(OUT/'status.json',dict(finished=n,total=len(tasks)))
    rows={a:[read(OUT/'eval'/a/(c['case']+'.json')) for c in cases] for a in ARMS}
    stats={}
    for arm,rs in rows.items():
        stats[arm]=dict(double=sum(r['captures']==2 for r in rs),first=sum(r['captures']>0 for r in rs),
            bad_fraction=sum(r['bad'] for r in rs)/sum(r['decisions'] for r in rs),
            collisions=sum(r['collisions'] for r in rs),team_p95_ms=float(np.percentile(np.concatenate([r['team_ms'] for r in rs]),95)),
            network=sum(r['network'] for r in rs),fresh=sum(r['fresh'] for r in rs))
    save(OUT/'report.json',dict(stats=stats,planner=paired(rows['stale_forecast'],rows['forecast']),
        student=paired(rows['goal_checked'],rows['checked'])))


if __name__=='__main__':run()
