"""E79 simulation protocol. One controller per car, no joint action arbitration."""
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import e77_actor as a

e = a.e
OUT = a.OUT.parents[1]/'e79'/a.OUT.name
RL = OUT/'rl'
PERIODS = (0, 1, 2, 4)
MAIN = 2
SEEDS = a.SEEDS


def prepare():
    excluded = {c['map_hash'] for path in [e.OUT/'development/cases.json',e.OUT/'blind/cases.json',
                e.prior.OUT/'cases.json',e.b.OUT/'cases.json',a.OUT/'development/cases.json',
                a.OUT/'blind/cases.json'] for c in e.read(path)}
    for split,seed,count in [('train',790101,25),('valid',790102,5),('test',790103,20)]:
        cs = e.b.cases(OUT/split, seed, count, 'e79'+split[0], excluded, starts_per_layout=10)
        hashes = {c['map_hash'] for c in cs}
        assert len(hashes)==count and not hashes & excluded
        assert len(cs)==len({c['case'] for c in cs})==count*10
        assert len({tuple(e.read(Path(c['path']))['worlds'][0]['initial'][:8]) for c in cs})==len(cs)
        for c in cs:
            assert e.b.map_key(e.read(Path(c['path']))['map'])==c['map_hash']
        excluded.update(hashes)
    e.save(OUT/'protocol.json',dict(periods=PERIODS,main=MAIN,delay_decisions=1,ttl=4,
        cycles=80,opponent=e.b.OUT.name,seeds=SEEDS,test='20 layouts x 10 starts',
        train='250 new episodes plus E76 archives',valid='50 new episodes plus E76 validation',
        primary='double capture by 80s',device=3,cpu_limit=96))


def cases(split):
    return e.read(OUT/split/'cases.json')


def run(c,period,controllers,cycles=80):
    assert period in PERIODS
    cfg=e.base.settings()
    cfg.update(cycles=cycles,pursuer_structure='local',search_experiment=None,
               isolated_planners=controllers,strict_zero_comm=period==0,peer_period=period or None)
    # Only per-cycle scratch traces go here. The caller persists the final result separately.
    with TemporaryDirectory(dir=os.environ.get('DM_SIM_SCRATCH', e.OUT/'scratch')) as tmp:
        tr=e.base.geometry.old.play_with_opponent(c,Path(tmp),**cfg)
    assert tr['strict_zero_comm']==(period==0) and tr['peer_period']==(period or None)
    assert tr['terminal'] or len(tr['logs'])==cycles
    known=[set(),set()]
    pending=[set(),set()]
    for t,row in enumerate(tr['logs']):
        arriving=bool(period and t and (t-1)%period==0)
        assert row['cycle']==t and row['delivered']==2*int(arriving)
        for i in (0,1):
            if arriving:
                known[i].update(pending[1-i])
            ages=row['peer_ages'][str(i)]
            assert list(ages.values())==([1+(t-1)%period] if period and t else [])
            assert set(row['sensor_stats'][str(i)]['local_captures'])==known[i]
            p=controllers[i]
            if hasattr(p,'records'):
                h=p.records[t][0][0][-1]
                assert bool(h[262])==bool(ages) and bool(h[-1])==bool(ages)
                if ages:
                    assert abs(h[-2]*12-next(iter(ages.values())))<1e-5
        if period and t%period==0:
            pending=[v.copy() for v in known]
        for event in row['captures']:
            known[event['pursuer']].add(event['target'])
    return tr


def planner(c,force=None):
    p=e.Driver(c,8,force=force)
    p.local_only=True
    return p


def records(ps):
    assert len(ps[0].records)==len(ps[1].records)
    return [ps[i].records[t][0] for t in range(len(ps[0].records)) for i in (0,1)]


def evaluate(c,arm,period,ps):
    dest=OUT/'results'/f'{arm}_p{period}'/(c['case']+'.json')
    if dest.exists():return
    tr=run(c,period,ps)
    latency=[s['sensor_stats'][i]['local_decision_ms']+s['sensor_stats'][i]['message_ms']+
             r['executor_ms'] for s in tr['logs'] for i,r in s['minco'].items()]
    assert np.isfinite(latency).all()
    e.save(dest,dict(case=c['case'],layout=c['layout'],arm=arm,period=period,
        delivered=sum(r['delivered'] for r in tr['logs']),latency=latency,**e.base.geometry.outcome(tr)))


def collect(c,split):
    path=OUT/split/'menus'/(c['case']+'.npz')
    if path.exists():return
    ps={i:planner(c) for i in range(2)}
    tr=run(c,MAIN,ps)
    rows=records(ps)
    rng=np.random.default_rng(c['seed'])
    feasible=[]
    for t in range(len(rows)//2):
        choices=[]
        for _,x,_,j,_ in rows[2*t:2*t+2]:
            if j<0:break
            ids=[j]
            for k in rng.permutation(len(x)):
                if min(np.linalg.norm(x[k,:2]-x[v,:2]) for v in ids)>.05:
                    ids.append(int(k))
            choices.append(ids)
        if len(choices)==2 and min(map(len,choices))>=2 and max(map(len,choices))>=4:
            feasible.append((t,choices))
    groups=[]
    # Uniformly cover time within each trajectory without using a capture switch.
    for block in np.array_split(np.arange(len(feasible)),min(8,len(feasible)) or 1):
        if not len(block):continue
        t,choices=feasible[rng.choice(block)]
        i=int(rng.choice([v for v in (0,1) if len(choices[v])>=4]))
        groups.append(dict(t=t,i=i,own=choices[i][:4],peer=choices[1-i][:2]))
    e.archive(path,rows,double=e.base.geometry.outcome(tr)['captures']==2,groups=np.asarray(
        [[g['t'],g['i'],*g['own'],*g['peer']] for g in groups],dtype=int).reshape(-1,8))


def branch_path(c,split,t,k):
    return OUT/split/'branches'/c['case']/f'{t}_{k}.json'


def branch(c,split,t,k):
    dest=branch_path(c,split,t,k)
    if dest.exists():return
    with np.load(OUT/split/'menus'/(c['case']+'.npz')) as f:
        g=f['groups']
        _,i,*ids=map(int,g[g[:,0]==t][0])
        x=f['x'][2*t:2*t+2]
        js={i:ids[k//2],1-i:ids[4+k%2]}
        original=f['j'][2*t:2*t+2]
        h=f['h'][2*t:2*t+2]
    ps={v:planner(c,{(t,v):(j,x[v,j])}) for v,j in js.items()}
    tr=run(c,MAIN,ps)
    for v,p in ps.items():
        assert p.applied==[(t,v)]
        hh,xx,j,_,_=p.records[t][0]
        assert original[v]==j
        np.testing.assert_allclose(hh,h[v],atol=1e-5,rtol=0)
        np.testing.assert_allclose(xx,x[v,:len(xx)],atol=1e-5,rtol=0)
    e.save(dest,dict(t=t,k=k,actions=[js[0],js[1]],**e.base.geometry.outcome(tr)))


def smoke():
    prepare()
    c=cases('train')[0]
    w=e.read(Path(c['path']))
    xy=w['worlds'][0]['initial']
    xy[:2]=[xy[4]-.01,xy[5]]
    with TemporaryDirectory(dir=OUT) as d:
        path=Path(d)/'smoke.json'
        e.save(path,w)
        for period in PERIODS:
            ps={i:planner(c) for i in range(2)}
            tr=run(dict(c,path=str(path)),period,ps,6)
            assert tr['logs'][0]['captures'] and len(tr['logs'])==6
            print(period,[r['delivered'] for r in tr['logs']],
                  [r['sensor_stats']['1']['local_captures'] for r in tr['logs']])
    ps={i:planner(c) for i in range(2)}
    run(c,2,ps,4)
    t=next(t for t in range(4) if all(len(p.records[t][0][1])>1 for p in ps.values()))
    forced={i:planner(c,{(t,i):(1,p.records[t][0][1][1])}) for i,p in ps.items()}
    run(c,2,forced,4)
    assert all(p.applied==[(t,i)] for i,p in forced.items())
    print('protocol OK')


if __name__=='__main__':
    torch.set_num_threads(1)
    smoke()
