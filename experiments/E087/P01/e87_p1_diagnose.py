"""Recover the first rejection and target availability, without re-running the game."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import fcntl
import multiprocessing as mp
from types import SimpleNamespace
from unittest.mock import patch
import time

import numpy as np
import torch
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[3] / "code/legacy_runs"))

from e87_follow import ROOT, P1, PROTOCOL, sim, b2, read, methods
import e87_body_motion as motion
from e87_p1.api import local_view
from e87_p1.evaluation import _cars
from e87_p1.planar.bridge import visible_target

OUT=ROOT/'P1'
DEST=OUT/'diagnostics'


def diagnose(arm,case,*,method=None,root=OUT):
    key='771_'+case['case']
    method=P1[arm]() if method is None else method
    folder=root/PROTOCOL/method.name/key
    run=read(folder/'run.json')
    s=run['summary']
    assert s['arm']==method.name and s['case']==case['case'] and s['seed']==771
    assert s['revision']==method.revision
    with np.load(folder/'motion.npz') as f:
        h,boxes=f['history'],f['boxes']
    # All groups use identical observer construction. B2 requests are taken
    # directly from the log. Recreate both external laws and check endpoints.
    observer=_cars(sim,methods.voronoi(),771)
    cars=[observer(i,case,None) for i in (0,1)]
    factory=method.factory
    policies=[factory(i,771) for i in (0,1)] if factory else None
    trackers,beliefs,maps=([getattr(c,field) for c in cars] for field in ('tracker','belief','local_map'))
    link=sim.Experiment('B2',{i:c.planner for i,c in enumerate(cars)},case,771)
    active=np.ones(2,dtype=bool)
    stats=Counter()
    for t,row in enumerate(run['logs']):
        start=h[100*t]
        poses=start[:,0]
        link.deliver(t)
        observations,plans={},{}
        for i,car in enumerate(cars):
            name='P'+str(i)
            info=row['local'][name]
            o,_=car.observe(t,start[i+2],poses[:2],active,boxes,link.receive(i,t))
            observations[i]=o
            detections=sim.sensed_cars(i+2,poses,boxes)
            assert list(o.camera_visible_ids)==info['camera'] and len(detections)==info['detections']
            plan=SimpleNamespace(endpoint=np.array(info['requested']),duration=info['duration'],
                                 pass_through=info['through'])
            plans[i]=plan
            car.planner.goal=plan.endpoint
            searching=False
            if policies:
                view=local_view(o,detections)
                actual=policies[i].propose(view)
                np.testing.assert_allclose(actual.endpoint,plan.endpoint,atol=1e-8,rtol=0.)
                assert actual.through==plan.pass_through and actual.duration==plan.duration
                if arm=='Pierson-local':
                    searching=not any(0<=view.time-x.time<=1.25 for x in view.targets)
                elif arm=='DACOOP-A-local':
                    searching=visible_target(view) is None
                stats['search' if searching else 'tracking']+=1
            reason='direct'
            if info['choice']!='policy':
                # Replay the primary command only. The saved rejected counts
                # include fallback attempts and cannot identify the first cause.
                req=motion.Request(plan.endpoint,plan.duration,plan.pass_through)
                track=motion.reserve(start[i+2],req,sim.SPEED[i+2])
                if track is None:
                    reason='dynamics'
                elif np.abs(track[:,0]).max()>9.:
                    reason='boundary'
                else:
                    points=np.repeat(o.local_map.points[:,:,None],2,axis=2)
                    if not motion.static_clear(track[:,0],points,motion.BUFFER):
                        reason='static'
                    else:
                        reason='vehicles'
                assert info['rejected']['static' if reason=='boundary' else reason]>0
            elif name in row['vetoed']:
                reason='veto'
            stats['actions']+=1
            stats[reason]+=1
            if policies:
                stats[('search_' if searching else 'tracking_')+reason]+=1
        path=h[100*t:100*t+101,:,0]
        events=[ev for ev in s['events'] if round(ev['time']*100)-ev['sample']==100*t]
        link.advance(t,path[:,2:],path[:,:2],active.copy(),events,observations,plans,
                     trackers,beliefs,maps,boxes,sim.RAYS)
        for ev in events:
            beliefs[ev['pursuer']].capture(ev['evader'])
            active[ev['evader']]=False
        for i,car in enumerate(cars):
            car.executed(path[:,i+2])
    link.check(s['cycles'])
    assert stats['actions']==2*s['cycles']
    return stats


def update(rows):
    summary={a:dict(sum([r[a] for r in rows],Counter())) for a in P1}
    b2.write(DEST/'summary.json',dict(matched=len(rows),arms=summary))
    lines=['# P1 首选动作诊断','',f'按固定清单顺序已核对 {len(rows)}/200 个三方配对起点。'
           '使用保存的 100 Hz 轨迹重建感知和通信，核对外部策略的原始请求。'
           '每次决策只记首个拒绝原因，各列为占全部追捕方单车决策的百分比。'
           '全局否决一列只计通过局部筛查的首选动作被否决。','',
           '| 方法 | 原样执行 | 动力学或制动 | 越出规划域 | 静态障碍 | 车间风险 | 全局否决 | 无目标搜索 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for arm,r in summary.items():
        columns=('direct','dynamics','boundary','static','vehicles','veto','search')
        cells=[f"{100*r.get(k,0)/r['actions']:.2f}%" if k!='search' or arm!='B2-common' else '—'
               for k in columns]
        lines.append('| '+arm+' | '+' | '.join(cells)+' |')
    lines+=['','Pierson 允许使用最近 1.25 秒的目标，DACOOP-A 使用最近 0.1 秒的目标。'
            '两者无目标时均选最远激光方向。B2 没有相同的搜索分支。'
            '该诊断只分析已执行轨迹，不能推断改变动作后能多赢多少局。']
    path=DEST/'report.md'
    tmp=path.with_suffix('.tmp')
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(path)


def replay(case):
    key='771_'+case['case']
    episode=DEST/(key+'.json')
    if not episode.exists():
        while not all((OUT/PROTOCOL/a/key/'run.json').exists() for a in P1):
            progress=read(OUT/'progress.json')
            if progress['failed'] or time.time()-progress['time']>900:
                raise RuntimeError('P1 incomplete or stale')
            time.sleep(8)
        b2.write(episode,{a:diagnose(a,case) for a in P1})
    return key,{a:Counter(r) for a,r in read(episode).items()}


def run():
    cases={c['case']:c for c in sim.development_cases()}
    rows=[]
    ordered=[cases[k[4:]] for k in read(OUT/'manifest.json')['keys']]
    with ProcessPoolExecutor(3,mp_context=mp.get_context('fork')) as pool:
        for key,result in pool.map(replay,ordered):
            rows.append(result)
            update(rows)
            print(time.ctime(),key,len(rows),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    DEST.mkdir(exist_ok=True)
    with (DEST/'run.lock').open('a') as lock,patch.object(b2.lidar,'raycast_lidar',b2.fast_scan):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
