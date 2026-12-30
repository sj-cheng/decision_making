"""Matched E77 blind starts. Audit strict local information at each decision."""
import fcntl
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

import e77_actor as a
e=a.e
from experiment_paths import output as experiment_output

OUT = experiment_output("E078")
ARMS=['reuse8','set8','hmcts256d8','set8_mail']+[f'{kind}_{s}' for kind in ('teacher','refine_il','refine_ppo') for s in a.SEEDS]


def rollout(c,arm,cycles):
    cfg=e.base.settings()
    cfg.update(cycles=cycles,pursuer_structure='local',search_experiment=None)
    def local():
        if arm in ('reuse8','set8','set8_mail'):
            p=e.b.Planner(('reuse' if arm=='reuse8' else 'set',8,e.b.SEED),c)
            p.independent_actions=True
        else:
            p=a.Actor(c,arm)
        return p
    if arm=='set8_mail':
        p=local()
        cfg.update(team_planner=p,search_experiment=p.driver)
    else:
        cfg.update(strict_zero_comm=True)
        if arm=='hmcts256d8':
            cfg.update(e52_budget=256,e52_depth=8,e52_time_ms=None)
        else:
            cfg.update(isolated_planners={i:local() for i in (0,1)})
    torch.manual_seed(c['seed'])
    with TemporaryDirectory(dir=e.OUT/'scratch') as directory:
        tr=e.base.geometry.old.play_with_opponent(c,Path(directory),**cfg)
    delivered=sum(row['delivered'] for row in tr['logs'])
    if arm!='set8_mail':
        assert tr['strict_zero_comm'] and delivered==0
        known=[set(),set()]
        for row in tr['logs']:
            for i in (0,1):
                assert set(row['sensor_stats'][str(i)]['local_captures'])==known[i]
                assert not row['peer_ages'][str(i)]
            for event in row['captures']:
                known[event['pursuer']].add(event['target'])
    times=[s['sensor_stats'][i]['local_decision_ms']+s['sensor_stats'][i]['message_ms']+
           s['coordination'].get('agent_planning_ms',{}).get(i,0.)+r['executor_ms']
           for s in tr['logs'] for i,r in s['minco'].items()]
    checks=[v['evaluations'] for s in tr['logs'] for v in s['search'].values()]
    assert all(np.isfinite(times))
    return dict(latency=times,average_checks=float(np.mean(checks)),case=c['case'],layout=c['layout'],seed=c['seed'],opponent=e.b.OUT.name,
                arm=arm,delivered=delivered,strict=tr['strict_zero_comm'],**e.base.geometry.outcome(tr))


def job(task):
    c,arm=task
    dest=OUT/'results'/arm/(c['case']+'.json')
    if dest.exists():return
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.with_suffix('.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        if not dest.exists():e.save(dest,rollout(c,arm,80))


def report(cases):
    def rows(tag):return [e.b.paired_record(OUT/'results'/tag/(c['case']+'.json'),c) for c in cases]
    summary={}
    for arm in ARMS:
        if not all((OUT/'results'/arm/(c['case']+'.json')).exists() for c in cases):continue
        r=rows(arm)
        summary[arm]=dict(n=len(r),single_car_p95_ms=float(np.percentile(np.concatenate([v['latency'] for v in r]),95)),
                          doubles=sum(x['captures']==2 for x in r),paired={})
        for base in ('reuse8','set8','hmcts256d8'):
            if not all((OUT/'results'/base/(c['case']+'.json')).exists() for c in cases):continue
            b=rows(base)
            delta=np.array([int(v['captures']==2)-int(w['captures']==2) for v,w in zip(r,b)])
            maps=np.array([v['layout'] for v in r])
            differences=np.array([delta[maps==m].mean() for m in np.unique(maps)])
            boot=np.random.default_rng(78001).choice(differences,(20000,len(differences))).mean(1)
            summary[arm]['paired'][base]=dict(**e.a.paired(r,b),map_interval=np.quantile(boot,[.025,.975]).tolist())
    if summary:
        with (OUT/'report.lock').open('a') as fd:
            fcntl.flock(fd,fcntl.LOCK_EX)
            old=e.read(OUT/'report.json') if (OUT/'report.json').exists() else {}
            if len(old)<=len(summary):e.save(OUT/'report.json',summary)


if __name__=='__main__':
    torch.set_num_threads(1)
    cases=e.read(a.OUT/'blind/cases.json')
    assert len(cases)==200
    if sys.argv[1]=='audit':
        out=[]
        for arm in ['reuse8','set8','hmcts256d8','teacher_771','refine_il_771','refine_ppo_771','set8_mail']:
            out.append(rollout(cases[0],arm,3))
            print(arm,out[-1]['delivered'],flush=True)
        assert out[-1]['delivered']>0
        e.save(OUT/'audit.json',out)
    else:
        assert (OUT/'audit.json').exists()
        workers=min(int(sys.argv[1]),len(os.sched_getaffinity(0)))
        tasks=[(c,ARMS[(i+j)%len(ARMS)]) for i,c in enumerate(cases) for j in range(len(ARMS))]
        with ProcessPoolExecutor(workers) as pool:
            for _ in pool.map(job,tasks):pass
        report(cases)
